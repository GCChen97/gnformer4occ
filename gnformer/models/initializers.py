import math
import numpy as np
import torch
from ..registry import INITIALIZERS



@INITIALIZERS.register
class UniformBox:
    """Sample metric coordinates with a private CPU generator."""
    def __init__(self, bounds, seed=999):
        bounds = torch.as_tensor(bounds, dtype=torch.float64)

        if bounds.shape != (3, 2) or not torch.isfinite(bounds).all():
            raise ValueError("bounds must be finite [[xmin,xmax],[ymin,ymax],[zmin,zmax]]")

        if (bounds[:, 1] <= bounds[:, 0]).any():
            raise ValueError("Each bound maximum must exceed its minimum")

        self.bounds = bounds
        self.seed = seed


    def __call__(self, num_queries):
        # Draw one complete axis at a time to reproduce the training configs.
        rng = np.random.default_rng(self.seed)
        axes = [rng.uniform(low, high, num_queries) for low, high in self.bounds.tolist()]
        return torch.from_numpy(np.stack(axes, axis=-1).astype(np.float32))


@INITIALIZERS.register
class PlanarGrid:
    def __init__(self, xy_bounds, z_heights):
        self.bounds = torch.as_tensor(xy_bounds, dtype=torch.float32)
        self.z = torch.as_tensor(z_heights, dtype=torch.float32)

        if self.bounds.shape != (2, 2) or not torch.isfinite(self.bounds).all():
            raise ValueError("xy_bounds must contain two finite min/max pairs")

        if (self.bounds[:, 1] <= self.bounds[:, 0]).any():
            raise ValueError("Grid maximum must exceed minimum")

        if self.z.ndim != 1 or self.z.numel() == 0 or not torch.isfinite(self.z).all():
            raise ValueError("z_heights must be a nonempty finite list")


    def __call__(self, num_queries):
        side = math.isqrt(num_queries // len(self.z))

        if side * side * len(self.z) != num_queries:
            raise ValueError("num_queries must equal len(z_heights) * side**2")

        xy = [low + (torch.arange(side) + 0.5) * (high - low) / side
              for low, high in self.bounds]
        z, y, x = torch.meshgrid(self.z, xy[1], xy[0], indexing="ij")

        return torch.stack((x, y, z), -1).reshape(-1, 3)

