from copy import deepcopy
from pathlib import Path
import random
import numpy as np
import torch
import torch.distributed as dist
from torch.utils._pytree import tree_flatten, tree_unflatten



def capture_rng_state():

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class CheckpointManager:
    def __init__(self, fabric):
        self.fabric = fabric


    def save(self, path, trainer, *, config):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {
            "model": trainer.model,
            "optimizer": trainer.optimizer,
            "trainer": trainer.state_dict(),
            "rng": capture_rng_state(),
            "config": deepcopy(config),
        }

        if trainer.scheduler is not None:
            state["scheduler"] = trainer.scheduler

        self.fabric.save(path, state)


    def load(self, path, trainer):
        state = self._read_and_broadcast(path)
        trainer.model.load_state_dict(state.pop("model"))
        trainer.optimizer.load_state_dict(state.pop("optimizer"))

        if trainer.scheduler is not None:
            trainer.scheduler.load_state_dict(state.pop("scheduler"))

        trainer.load_state_dict(state["trainer"])
        restore_rng_state(state["rng"])

        return state["config"]


    def load_model(self, path, model, allowed_missing_prefixes=()):
        state = self._read_and_broadcast(path, model_only=True)

        if allowed_missing_prefixes:
            incompatible = model.load_state_dict(state["model"], strict=False)
            unexpected = incompatible.unexpected_keys

            def unwrap_name(name):
                while name.startswith(("module.", "_forward_module.")):
                    name = name.split(".", 1)[1]

                return name

            missing = [
                name for name in incompatible.missing_keys
                if not any(
                    unwrap_name(name) == prefix
                    or unwrap_name(name).startswith(prefix + ".")
                    for prefix in allowed_missing_prefixes
                )
            ]

            if unexpected or missing:
                raise RuntimeError(
                    f"Incompatible finetune checkpoint: unexpected={unexpected}, "
                    f"missing={missing}"
                )
        else:
            model.load_state_dict(state["model"])

        return state.get("config")


    def _read_and_broadcast(self, path, model_only=False):
        state = None
        error = None

        if self.fabric.is_global_zero:
            try:
                state = torch.load(path, map_location="cpu", weights_only=False)

                if model_only:
                    state = {"model": state["model"], "config": state.get("config")}
            except Exception as exc:
                error = f"Failed to load checkpoint {path}: {exc}"

        error = self.fabric.broadcast(error, src=0)

        if error is not None:
            raise RuntimeError(error)

        if self.fabric.world_size == 1:

            return state

        metadata = None

        if self.fabric.is_global_zero:
            leaves, structure = tree_flatten(state)
            tensors = {
                index: (value.shape, value.dtype)
                for index, value in enumerate(leaves) if isinstance(value, torch.Tensor)
            }
            metadata = (
                structure,
                [None if i in tensors else v for i, v in enumerate(leaves)],
                tensors,
                getattr(state["model"], "_metadata", None),
            )

        # Broadcast only small metadata as an object; large weights use tensor collectives.
        structure, values, tensors, model_metadata = self.fabric.broadcast(metadata, src=0)
        device = self.fabric.device if dist.get_backend() == "nccl" else torch.device("cpu")

        for index, (shape, dtype) in tensors.items():
            value = (
                leaves[index].to(device).contiguous()
                if self.fabric.is_global_zero
                else torch.empty(shape, dtype=dtype, device=device)
            )
            dist.broadcast(value, src=0)
            values[index] = leaves[index] if self.fabric.is_global_zero else value.cpu()

        state = tree_unflatten(values, structure)

        if model_metadata is not None:
            state["model"]._metadata = model_metadata

        return state
