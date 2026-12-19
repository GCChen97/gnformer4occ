from dataclasses import dataclass
import torch



@dataclass
class EvaluationResult:
    statistics: dict[str, torch.Tensor]
    class_iou: torch.Tensor


def _query_semantics(trainer, coordinates, gaussians):
    all_logits = []
    all_covered_indices = []

    for index, sample_coordinates in enumerate(coordinates):
        sample_gaussians = trainer.select_gaussians(gaussians, slice(index, index + 1))
        logit_chunks = []
        covered_chunks = []
        size = trainer.metric_chunk_size or max(sample_coordinates.shape[0], 1)

        for start in range(0, max(sample_coordinates.shape[0], 1), size):
            chunk = sample_coordinates[start:start + size]
            aggregation = trainer.aggregate_semantics([chunk], sample_gaussians)[0]
            logit_chunks.append(trainer.decode_full_semantics(
                chunk,
                aggregation.features,
                aggregation.densities,
                aggregation.point_indices,
            ))
            covered_chunks.append(aggregation.point_indices + start)

        all_logits.append(torch.cat(logit_chunks))
        all_covered_indices.append(torch.cat(covered_chunks))

    return all_logits, all_covered_indices


def evaluate(trainer, dataloader):
    trainer.model.eval()
    fabric = trainer.fabric
    num_classes = len(trainer.class_names)
    ignore_idx = trainer.ignore_idx
    totals = torch.zeros(7, dtype=torch.float64, device=fabric.device)
    generator = torch.Generator(device=fabric.device).manual_seed(trainer.seed)
    semantic_confusion = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.float64,
        device=fabric.device,
    )
    geometric_confusion = torch.zeros(
        2,
        2,
        dtype=torch.float64,
        device=fabric.device,
    )

    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(fabric.device, non_blocking=True)
            semantic_coordinates, density_coordinates = trainer.prepare_coordinates(batch)
            gaussians = trainer.predict_gaussians(batch)
            semantic_logits, covered_indices = _query_semantics(
                trainer, semantic_coordinates, gaussians,
            )
            ce_logits = []
            ce_labels = []

            for logits, labels, covered in zip(
                semantic_logits, batch.semantic_labels, covered_indices,
            ):
                selected = trainer.semantic_sampler(labels, covered).indices
                ce_logits.append(logits[selected])
                ce_labels.append(labels[selected])

            density_aggregations = (
                trainer.aggregate_density(density_coordinates, gaussians)
                if trainer.criterion.density.should_compute(trainer.global_step) else []
            )
            losses = trainer.compute_losses(
                ce_logits, ce_labels, density_aggregations,
                density_coordinates, gaussians, generator,
            )
            totals[0] += losses.total.detach().double()
            totals[1] += losses.semantic_ce.detach().double()
            totals[2] += losses.density_nll.detach().double()
            totals[3] += losses.statistics["loss_volume"].double()
            totals[4] += losses.statistics["loss_sparse"].double()
            totals[5] += losses.statistics["loss_correction"].double()
            totals[6] += 1

            for logits, labels in zip(semantic_logits, batch.semantic_labels):
                predictions = logits.argmax(-1)
                valid = labels != ignore_idx
                targets = labels[valid]
                predictions = predictions[valid]
                semantic_indices = targets * num_classes + predictions
                semantic_confusion += torch.bincount(
                    semantic_indices,
                    minlength=num_classes * num_classes,
                ).reshape(num_classes, num_classes)
                target_occupied = targets != 0
                predicted_occupied = predictions != 0
                geometric_indices = target_occupied * 2 + predicted_occupied
                geometric_confusion += torch.bincount(
                    geometric_indices,
                    minlength=4,
                ).reshape(2, 2)

    totals = fabric.all_reduce(totals, reduce_op="sum")
    semantic_confusion = fabric.all_reduce(
        semantic_confusion,
        reduce_op="sum",
    )
    geometric_confusion = fabric.all_reduce(
        geometric_confusion,
        reduce_op="sum",
    )

    if totals[6] == 0:
        raise RuntimeError("validation dataloader produced no samples")

    semantic_intersection = semantic_confusion.diag()
    semantic_union = (
        semantic_confusion.sum(0)
        + semantic_confusion.sum(1)
        - semantic_intersection
    )
    class_iou = semantic_intersection / semantic_union.clamp_min(1)
    class_iou[semantic_union == 0] = torch.nan
    geometric_intersection = geometric_confusion.diag()
    geometric_union = (
        geometric_confusion.sum(0)
        + geometric_confusion.sum(1)
        - geometric_intersection
    )
    geometric_iou = geometric_intersection[1] / geometric_union[1].clamp_min(1)
    object_iou = class_iou[1:ignore_idx]
    statistics = {
        "eval/loss": totals[0] / totals[6],
        "eval/ce": totals[1] / totals[6],
        "eval/gmm": totals[2] / totals[6],
        "eval/loss_volume": totals[3] / totals[6],
        "eval/loss_sparse": totals[4] / totals[6],
        "eval/loss_correction": totals[5] / totals[6],
        "eval/weight_semantic": trainer.criterion.semantic.weight_at(trainer.global_step),
        "eval/weight_density": trainer.criterion.density.weight_at(trainer.global_step),
        "IoU/Geo": geometric_iou,
        "IoU/nempty_mIoU": object_iou.nanmean(),
    }

    return EvaluationResult(statistics=statistics, class_iou=class_iou)
