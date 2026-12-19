from dataclasses import dataclass
from contextlib import nullcontext
import math
import torch
from .. import build_coordinate_sampler, build_loss
from ..data import SceneBatch
from ..losses import LossResult
from ..models.gnfield import decode_covered_logits
from ..registry import TRAINERS
from .gnfield_evaluator import evaluate



@dataclass
class TrainingStepResult:
    losses: LossResult
    statistics: dict[str, torch.Tensor]
    batch_size: int
    semantic_confusion: torch.Tensor | None = None
    geometric_confusion: torch.Tensor | None = None


class GNFormerTrainer:
    def __init__(self, model, semantic_sampler, criterion,
                 optimizer=None, scheduler=None, fabric=None,
                 accumulation_steps=1, gradient_clip_norm=None, seed=0,
                 class_names=None, ignore_idx=None, metric_chunk_size=None):
        if type(accumulation_steps) is not int or accumulation_steps <= 0:
            raise ValueError("accumulation_steps must be a positive integer")

        if gradient_clip_norm is not None and gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be null or positive")

        if metric_chunk_size is not None and (
            type(metric_chunk_size) is not int or metric_chunk_size <= 0
        ):
            raise ValueError("metric_chunk_size must be null or a positive integer")

        if (class_names is None) != (ignore_idx is None):
            raise ValueError("class_names and ignore_idx must be provided together")

        if class_names is not None:
            class_names = tuple(class_names)

            if ignore_idx != len(class_names) - 1:
                raise ValueError("ignore_idx must be the final class index")

        self.model = model
        self.semantic_sampler = semantic_sampler
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.fabric = fabric
        self.accumulation_steps = accumulation_steps
        self.gradient_clip_norm = gradient_clip_norm
        self.seed = seed
        self.class_names = class_names
        self.ignore_idx = ignore_idx
        self.metric_chunk_size = metric_chunk_size
        self.global_step = 0
        self.epoch = 0
        self.batch_offset = 0
        self._generators = {}
        self._pending_generator_states = {}


    def prepare_coordinates(self, batch):

        return batch.semantic_coordinates, batch.density_coordinates


    def predict_gaussians(self, batch):
        rays = self.model.compute_rays(
            batch.images.shape[-2:], batch.intrinsics, batch.T_scene__cam,
        )

        return self.model(batch.images, batch.intrinsics, batch.T_scene__cam, rays)


    def aggregate_semantics(self, coordinates, gaussians):

        return self.model.aggregate_semantics(coordinates, gs_of_field=gaussians)


    def aggregate_density(self, coordinates, gaussians):

        return self.model.aggregate_density(coordinates, gs_of_field=gaussians)


    def decode_selected_semantics(self, coordinates, features, densities):

        return self.model.decode_semantics(coordinates, features)


    def decode_full_semantics(self, coordinates, features, densities, covered):

        return decode_covered_logits(
            self.model.decode_semantics, coordinates, features, covered,
            len(self.class_names),
        )


    def gaussian_parameters(self, gaussians):

        return gaussians["means"], gaussians["scales"], gaussians["quaternions"]


    def compute_losses(self, semantic_logits, semantic_labels,
                       density_aggregations, density_coordinates, gaussians,
                       generator):
        means, scales, quaternions = self.gaussian_parameters(gaussians)

        return self.criterion(
            semantic_logits, semantic_labels, density_aggregations,
            density_coordinates, means, scales, quaternions, generator,
            step=self.global_step,
        )


    def semantic_gaussian_count(self, gaussians):

        return math.prod(self.gaussian_parameters(gaussians)[1].shape[:2])


    def select_gaussians(self, gaussians, index):

        return {name: value[index] for name, value in gaussians.items()}


    def training_metrics(self, statistics, dataset):
        metrics = {
            "train/loss": statistics["total"],
            "train/gmm": statistics["density_nll"],
            "train/ce": statistics["semantic_ce"],
            "train/loss_volume": statistics["loss_volume"],
            "train/loss_sparse": statistics["loss_sparse"],
            "train/loss_correction": statistics["loss_correction"],
            "train/weight_semantic": statistics["weight_semantic"],
            "train/weight_density": statistics["weight_density"],
            "statistics/uncovered_gaussian_ratio": (
                1 - statistics["semantic_hit_gaussians"] / statistics["gaussian_count"]
            ),
            **{
                name: value for name, value in statistics.items()
                if name.startswith(("IoU_train/", "statistics/", "gradients/"))
            },
        }

        if hasattr(dataset, "grid_size"):
            voxel_count = math.prod(dataset.grid_size) * statistics["sample_count"]
            metrics["statistics/sampled_ratio_logits"] = statistics["semantic_covered"] / voxel_count
            metrics["statistics/covered_ratio densities"] = statistics["density_points"] / voxel_count

        return metrics


    def evaluate(self, dataloader):
        result = evaluate(self, dataloader)

        return {
            **result.statistics,
            **{
                f"IoU/{name}": iou
                for name, iou in zip(self.class_names, result.class_iou)
            },
            "tables/eval-IoUs": "\n".join([
                f'| IoU: {result.statistics["IoU/Geo"].item() * 100:.2f}',
                f'| mIoU: {result.statistics["IoU/nempty_mIoU"].item() * 100:.2f}',
                *[
                    f"| {name}: {iou.item() * 100:.2f}"
                    for name, iou in zip(self.class_names, result.class_iou)
                ],
            ]),
        }


    def _generator(self, device):
        key = str(device)

        if key not in self._generators:
            generator = torch.Generator(device=device)
            rank = 0 if self.fabric is None else self.fabric.global_rank
            generator.manual_seed(self.seed + rank)

            if key in self._pending_generator_states:
                generator.set_state(self._pending_generator_states.pop(key))

            self._generators[key] = generator

        return self._generators[key]


    def _compute_training_confusion(self, coordinates, labels, aggregations):
        if self.class_names is None:
            raise RuntimeError("training IoU requires class_names and ignore_idx")

        num_classes = len(self.class_names)
        device = coordinates[0].device
        semantic_confusion = torch.zeros(
            num_classes,
            num_classes,
            dtype=torch.int64,
            device=device,
        )
        geometric_confusion = torch.zeros(
            2,
            2,
            dtype=torch.int64,
            device=device,
        )

        with torch.no_grad():
            for sample_coordinates, sample_labels, aggregation in zip(
                coordinates,
                labels,
                aggregations,
            ):
                covered = torch.zeros(
                    sample_coordinates.shape[0], dtype=torch.bool, device=device,
                )
                covered[aggregation.point_indices] = True
                chunk_size = self.metric_chunk_size or max(sample_coordinates.shape[0], 1)

                for start in range(0, sample_coordinates.shape[0], chunk_size):
                    stop = start + chunk_size
                    logits = self.decode_full_semantics(
                        sample_coordinates[start:stop],
                        aggregation.features[start:stop],
                        aggregation.densities[start:stop],
                        covered[start:stop].nonzero().flatten(),
                    )
                    targets = sample_labels[start:stop]
                    valid = targets != self.ignore_idx
                    targets = targets[valid]
                    predictions = logits.argmax(-1)[valid]
                    semantic_indices = targets * num_classes + predictions
                    semantic_confusion += torch.bincount(
                        semantic_indices,
                        minlength=num_classes * num_classes,
                    ).reshape(num_classes, num_classes)
                    geometric_indices = (targets != 0) * 2 + (predictions != 0)
                    geometric_confusion += torch.bincount(
                        geometric_indices,
                        minlength=4,
                    ).reshape(2, 2)

        return semantic_confusion, geometric_confusion


    def compute_training_step(self, batch, *, compute_metrics=False, gaussians=None):
        if not isinstance(batch, SceneBatch):
            raise TypeError("GNFormerTrainer expects a SceneBatch")

        generator = self._generator(batch.images.device)
        semantic_coordinates, density_coordinates = self.prepare_coordinates(batch)

        if gaussians is None:
            gaussians = self.predict_gaussians(batch)

        semantic_aggregations = self.aggregate_semantics(semantic_coordinates, gaussians)
        semantic_logits = []
        semantic_labels = []
        statistics = {
            "semantic_candidates": 0,
            "semantic_covered": 0,
            "semantic_selected": 0,
            "semantic_selected_object": 0,
            "semantic_selected_empty": 0,
            "semantic_hit_gaussians": 0,
            "gaussian_count": self.semantic_gaussian_count(gaussians),
            "density_points": sum(
                coordinates.shape[0] for coordinates in density_coordinates
            ),
        }

        for coordinates, labels, aggregation in zip(
            semantic_coordinates,
            batch.semantic_labels,
            semantic_aggregations,
        ):
            selection = self.semantic_sampler(
                labels,
                aggregation.point_indices,
                generator=generator,
            )
            selected = selection.indices
            semantic_logits.append(self.decode_selected_semantics(
                coordinates[selected], aggregation.features[selected],
                aggregation.densities[selected],
            ))
            semantic_labels.append(labels[selected])
            statistics["semantic_candidates"] += labels.numel()
            statistics["semantic_covered"] += selection.statistics["covered"]
            statistics["semantic_selected"] += selected.numel()
            statistics["semantic_selected_object"] += selection.statistics["selected_object"]
            statistics["semantic_selected_empty"] += selection.statistics["selected_empty"]
            statistics["semantic_hit_gaussians"] += aggregation.gaussian_indices.unique().numel()

        density_loss = self.criterion.density
        density_aggregations = []

        if density_loss.should_compute(self.global_step):
            with torch.set_grad_enabled(
                torch.is_grad_enabled() and density_loss.weight_at(self.global_step) > 0
            ):
                density_aggregations = self.aggregate_density(density_coordinates, gaussians)
        statistics["density_covered"] = sum(
            result.point_indices.unique().numel()
            for result in density_aggregations
        )
        statistics["density_hit_gaussians"] = sum(
            result.gaussian_indices.unique().numel()
            for result in density_aggregations
        )
        losses = self.compute_losses(
            semantic_logits, semantic_labels, density_aggregations,
            density_coordinates, gaussians, generator,
        )
        tensor_statistics = dict(losses.statistics)
        tensor_statistics.update({
            name: losses.total.new_tensor(value, dtype=torch.float64)
            for name, value in statistics.items()
        })
        semantic_confusion = None
        geometric_confusion = None

        if compute_metrics:
            semantic_confusion, geometric_confusion = self._compute_training_confusion(
                semantic_coordinates,
                batch.semantic_labels,
                semantic_aggregations,
            )

        return TrainingStepResult(
            losses=losses,
            statistics=tensor_statistics,
            batch_size=batch.images.shape[0],
            semantic_confusion=semantic_confusion,
            geometric_confusion=geometric_confusion,
        )


    def _check_gradients(self):
        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(
                    f"Non-finite gradient at step {self.global_step}: {name}"
                )


    def gradient_metrics(self):
        gradients = [
            parameter.grad.detach()
            for parameter in self.model.parameters()
            if parameter.grad is not None
        ]

        return {"statistics/grad_norm": torch.nn.utils.get_total_norm(gradients)}


    @staticmethod
    def _accumulate_statistics(sums, result):
        loss_names = {
            "total", "semantic_ce", "density_nll", "loss_volume",
            "loss_sparse", "loss_correction",
            "weight_semantic", "weight_density",
        } | result.losses.statistics.keys()

        for name, value in result.statistics.items():
            value = value.detach().double()

            if name in loss_names:
                value = value * result.batch_size

            sums[name] = sums.get(name, torch.zeros_like(value)) + value


    def _reduce_statistics(self, sums, sample_count):
        names = tuple(sums)
        sample_count = next(iter(sums.values())).new_tensor(float(sample_count))
        packed = torch.stack((*[sums[name] for name in names], sample_count))

        if self.fabric is not None:
            packed = self.fabric.all_reduce(packed, reduce_op="sum")

        reduced = dict(zip(names, packed[:-1]))

        for name in (
            "total", "semantic_ce", "density_nll", "loss_volume",
            "loss_sparse", "loss_correction",
            "weight_semantic", "weight_density",
        ):
            if name in reduced:
                reduced[name] = reduced[name] / packed[-1]

        reduced["sample_count"] = packed[-1]

        return reduced


    def _training_iou_statistics(self, semantic_confusion, geometric_confusion):
        if self.fabric is not None:
            semantic_confusion = self.fabric.all_reduce(
                semantic_confusion,
                reduce_op="sum",
            )
            geometric_confusion = self.fabric.all_reduce(
                geometric_confusion,
                reduce_op="sum",
            )

        semantic_intersection = semantic_confusion.diag()
        semantic_union = (
            semantic_confusion.sum(0)
            + semantic_confusion.sum(1)
            - semantic_intersection
        )
        class_iou = semantic_intersection.double() / semantic_union.clamp_min(1)
        class_iou[semantic_union == 0] = torch.nan
        geometric_intersection = geometric_confusion.diag()
        geometric_union = (
            geometric_confusion.sum(0)
            + geometric_confusion.sum(1)
            - geometric_intersection
        )
        geometric_iou = (
            geometric_intersection[1].double()
            / geometric_union[1].clamp_min(1)
        )
        statistics = {
            "IoU_train/Geo": geometric_iou,
            "IoU_train/nempty_mIoU": class_iou[1:self.ignore_idx].nanmean(),
        }
        statistics.update({
            f"IoU_train/{name}": iou
            for name, iou in zip(self.class_names, class_iou)
        })

        return statistics


    def fit(self, train_loader, total_steps, *, log_every=0,
            validate_every=0, checkpoint_every=0,
            log_callback=None, validation_callback=None,
            checkpoint_callback=None, progress_callback=None):
        if self.fabric is None or self.optimizer is None:
            raise RuntimeError("fit requires fabric and optimizer")

        if type(total_steps) is not int or total_steps <= self.global_step:
            raise ValueError("total_steps must be an integer greater than global_step")

        self.model.train()
        self.optimizer.zero_grad()
        micro_step = 0
        accumulated_statistics = {}
        accumulated_samples = 0
        semantic_confusion = None
        geometric_confusion = None
        while self.global_step < total_steps:
            distributed_sampler = getattr(train_loader, "sampler", None)
            loader_generator = getattr(train_loader, "generator", None)
            loader_had_batch = False

            if loader_generator is not None:
                loader_generator.manual_seed(self.seed + self.epoch)

            if hasattr(train_loader, "_num_iter_calls"):
                train_loader._num_iter_calls = self.epoch

            if hasattr(distributed_sampler, "set_epoch"):
                distributed_sampler.set_epoch(self.epoch)

            batch_start = getattr(
                getattr(train_loader, "batch_sampler", None), "start_batch", 0,
            )

            for batch_index, batch in enumerate(train_loader, start=batch_start):
                loader_had_batch = True

                if batch_index < self.batch_offset:
                    continue

                batch = batch.to(self.fabric.device, non_blocking=True)

                micro_step += 1
                is_update = micro_step == self.accumulation_steps
                initial_log = bool(
                    log_every and log_callback is not None and self.global_step == 0
                )
                scheduled_log = bool(
                    log_every
                    and log_callback is not None
                    and (self.global_step + 1) % log_every == 0
                )
                will_log = initial_log or scheduled_log
                context = self.fabric.no_backward_sync(
                    self.model, enabled=not is_update
                ) if hasattr(self.fabric, "no_backward_sync") else nullcontext()

                with context:
                    result = self.compute_training_step(batch, compute_metrics=will_log)
                    loss = result.losses.total

                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Non-finite loss at step {self.global_step}; "
                            f"samples={batch.sample_ids}"
                        )

                    self.fabric.backward(loss / self.accumulation_steps)

                self._accumulate_statistics(accumulated_statistics, result)
                accumulated_samples += result.batch_size

                if result.semantic_confusion is not None:
                    semantic_confusion = (
                        result.semantic_confusion
                        if semantic_confusion is None
                        else semantic_confusion + result.semantic_confusion
                    )
                    geometric_confusion = (
                        result.geometric_confusion
                        if geometric_confusion is None
                        else geometric_confusion + result.geometric_confusion
                    )

                del result, loss
                self.batch_offset = batch_index + 1

                if not is_update:
                    continue

                self._check_gradients()

                if will_log:
                    learning_rate = self.optimizer.param_groups[0]["lr"]
                    gradient_metrics = self.gradient_metrics()

                    statistics = self._reduce_statistics(
                        accumulated_statistics,
                        accumulated_samples,
                    )
                    statistics.update(self._training_iou_statistics(
                        semantic_confusion,
                        geometric_confusion,
                    ))
                    statistics["statistics/lr"] = learning_rate
                    statistics.update(gradient_metrics)

                    if initial_log:
                        log_callback(0, statistics)

                if self.gradient_clip_norm is not None:
                    self.fabric.clip_gradients(
                        self.model,
                        self.optimizer,
                        max_norm=self.gradient_clip_norm,
                    )

                self.optimizer.step()
                self.optimizer.zero_grad()

                if self.scheduler is not None:
                    self.scheduler.step()

                micro_step = 0
                self.global_step += 1

                if progress_callback is not None:
                    progress_callback(self.global_step)

                if scheduled_log:
                    log_callback(self.global_step, statistics)

                accumulated_statistics = {}
                accumulated_samples = 0
                semantic_confusion = None
                geometric_confusion = None

                should_validate = bool(
                    validate_every and self.global_step % validate_every == 0
                    and validation_callback is not None
                )
                should_checkpoint = bool(
                    checkpoint_every and self.global_step % checkpoint_every == 0
                )

                if checkpoint_callback is not None and should_checkpoint:
                    checkpoint_callback(self)

                if should_validate:
                    validation_callback(self)
                    self.model.train()

                if self.global_step >= total_steps:

                    return

            if not loader_had_batch:
                raise RuntimeError("train_loader produced no batches")

            self.epoch += 1
            self.batch_offset = 0


    def state_dict(self):

        return {
            "global_step": self.global_step,
            "epoch": self.epoch,
            "batch_offset": self.batch_offset,
            "generator_states": {
                key: generator.get_state()
                for key, generator in self._generators.items()
            },
        }


    def load_state_dict(self, state):
        self.global_step = int(state["global_step"])
        self.epoch = int(state["epoch"])
        self.batch_offset = int(state["batch_offset"])
        self._generators.clear()
        self._pending_generator_states = dict(state.get("generator_states", {}))


    @classmethod
    def from_config(cls, model, optimizer, scheduler, fabric, seed, spec,
                    sampling, loss, evaluation=None,
                    accumulation_steps=1, gradient_clip_norm=None, **trainer_options):
        semantic_sampler = build_coordinate_sampler(
            sampling["semantic"], ignore_idx=spec.ignore_idx,
        )
        criterion = build_loss(
            loss,
            num_classes=spec.num_classes,
            ignore_idx=spec.ignore_idx,
            class_weights=spec.class_weights,
        ).to(fabric.device)

        return cls(
            model,
            semantic_sampler,
            criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            fabric=fabric,
            seed=seed,
            class_names=spec.class_names,
            ignore_idx=spec.ignore_idx,
            metric_chunk_size=(evaluation or {}).get("chunk_size"),
            accumulation_steps=accumulation_steps,
            gradient_clip_norm=gradient_clip_norm,
            **trainer_options,
        )


TRAINERS.register(GNFormerTrainer.from_config, name="GNFormerTrainer")
