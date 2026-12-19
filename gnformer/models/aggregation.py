from dataclasses import dataclass
import math
import torch
from torch import nn
from .geometry import quaternion_to_matrix



@dataclass
class SemanticAggregation:
    densities: torch.Tensor
    features: torch.Tensor
    point_indices: torch.Tensor
    gaussian_indices: torch.Tensor


@dataclass
class DensityAggregation:
    densities: torch.Tensor
    point_indices: torch.Tensor
    gaussian_indices: torch.Tensor


class GaussianAggregation(nn.Module):
    """Explicit semantic and density queries backed by torch_gmm."""
    def __init__(self, semantic_sigma=3.0, density_sigma=6.0,
                 perf_mode="infer", backend="auto"):
        super().__init__()

        if not all(math.isfinite(value) and value > 0 for value in (semantic_sigma, density_sigma)):
            raise ValueError("Aggregation sigmas must be finite and positive")

        if perf_mode not in ("train", "infer"):
            raise ValueError("perf_mode must be train or infer")

        if backend not in ("auto", "torch", "cuda"):
            raise ValueError("backend must be auto, torch or cuda")

        self.semantic_sigma = semantic_sigma
        self.density_sigma = density_sigma

        self.backend = backend
        self.perf_mode = perf_mode


    def _aggregate(self, points, means, scales, quaternions, features, sigma):
        try:
            from torch_gmm import local_agg_gmm, local_agg_gmm_torch, local_agg_gmm_cuda
        except ImportError as exc:
            raise ImportError("Query aggregation requires torch_gmm; install the external torch-gmm package") from exc

        aggregate = {
            "auto": local_agg_gmm,
            "torch": local_agg_gmm_torch,
            "cuda": local_agg_gmm_cuda,
        }[self.backend]
        options = {} if self.backend == "torch" else {"perf_mode": self.perf_mode}

        with torch.autocast(device_type=points.device.type, enabled=False):
            densities, aggregated_features, point_indices, gaussian_indices = aggregate(
                points.float(),
                means.float(),
                scales.float(),
                quaternion_to_matrix(quaternions.float()),
                None if features is None else features.float(),
                sigma,
                axes_order=[0, 1, 2],
                ret_idx=True,
                mahal_filter=True,
                normalize_feat=False,
                **options,
            )

        return densities, aggregated_features, point_indices, gaussian_indices


    def semantic(self, points, means, scales, quaternions, features):
        densities, aggregated_features, point_indices, gaussian_indices = self._aggregate(
            points, means, scales, quaternions, features, self.semantic_sigma
        )

        return SemanticAggregation(
            densities=densities,
            features=aggregated_features,
            point_indices=point_indices,
            gaussian_indices=gaussian_indices,
        )


    def density(self, points, means, scales, quaternions):
        densities, _, point_indices, gaussian_indices = self._aggregate(
            points, means, scales, quaternions, None,
            self.density_sigma if self.training else self.semantic_sigma,
        )

        return DensityAggregation(
            densities=densities,
            point_indices=point_indices,
            gaussian_indices=gaussian_indices,
        )
