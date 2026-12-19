from dataclasses import dataclass
import torch



@dataclass
class SceneBatch:
    images: torch.Tensor
    intrinsics: torch.Tensor
    T_scene__cam: torch.Tensor
    semantic_coordinates: list[torch.Tensor]
    semantic_labels: list[torch.Tensor]
    density_coordinates: list[torch.Tensor]
    sample_ids: list
    metadata: list[dict]
    T_global__scene: torch.Tensor | None = None


    def __post_init__(self):
        batch_size = self.images.shape[0]
        fields = {
            "semantic_coordinates": self.semantic_coordinates,
            "semantic_labels": self.semantic_labels,
            "density_coordinates": self.density_coordinates,
            "sample_ids": self.sample_ids,
            "metadata": self.metadata,
        }

        if any(len(value) != batch_size for value in fields.values()):
            lengths = {name: len(value) for name, value in fields.items()}
            raise ValueError(f"SceneBatch list fields must match batch size {batch_size}: {lengths}")

        for coordinates, labels in zip(self.semantic_coordinates, self.semantic_labels):
            if coordinates.ndim != 2 or coordinates.shape[-1] != 3:
                raise ValueError("semantic_coordinates entries must have shape [N,3]")

            if labels.ndim != 1 or labels.shape[0] != coordinates.shape[0]:
                raise ValueError("semantic_labels entries must match semantic coordinates")

        if any(points.ndim != 2 or points.shape[-1] != 3 for points in self.density_coordinates):
            raise ValueError("density_coordinates entries must have shape [N,3]")


    def to(self, device, *, non_blocking=False):

        return SceneBatch(
            images=self.images.to(device, non_blocking=non_blocking),
            intrinsics=self.intrinsics.to(device, non_blocking=non_blocking),
            T_scene__cam=self.T_scene__cam.to(device, non_blocking=non_blocking),
            semantic_coordinates=[value.to(device, non_blocking=non_blocking)
                                  for value in self.semantic_coordinates],
            semantic_labels=[value.to(device, non_blocking=non_blocking)
                             for value in self.semantic_labels],
            density_coordinates=[value.to(device, non_blocking=non_blocking)
                                 for value in self.density_coordinates],
            sample_ids=self.sample_ids,
            metadata=self.metadata,
            T_global__scene=(
                None if self.T_global__scene is None
                else self.T_global__scene.to(device, non_blocking=non_blocking)
            ),
        )
