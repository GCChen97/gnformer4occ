from dataclasses import dataclass
import torch



@dataclass(frozen=True)
class DatasetSpec:
    class_names: tuple[str, ...]
    ignore_idx: int
    class_weights: torch.Tensor | None = None


    def __post_init__(self):
        class_names = tuple(self.class_names)
        object.__setattr__(self, "class_names", class_names)

        if len(class_names) < 2 or any(not isinstance(name, str) or not name for name in class_names):
            raise ValueError("class_names must contain at least two non-empty names")

        if self.ignore_idx != len(class_names) - 1:
            raise ValueError("ignore_idx must be the final class index")

        if self.class_weights is not None:
            weights = torch.as_tensor(self.class_weights, dtype=torch.float32)

            if weights.shape != (len(class_names),):
                raise ValueError("class_weights must match class_names")

            if not torch.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("class_weights must be finite and non-negative")

            object.__setattr__(self, "class_weights", weights)


    @property
    def num_classes(self):

        return len(self.class_names)
