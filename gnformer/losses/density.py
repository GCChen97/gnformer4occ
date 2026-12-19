"""FLM density loss with a sampled correction for truncated aggregation."""
import math

import torch

from ..models.geometry import quaternion_to_matrix
from .base import WeightedLoss



class GaussianDensityNLL(WeightedLoss):
    def __init__(self, epsilon=1e-8, correction_samples=0,
                 volume_hit_only=False, weight=1.0, schedule=None, do_log=False):
        super().__init__(weight, schedule, do_log)

        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")

        if type(correction_samples) is not int or correction_samples < 0:
            raise ValueError("correction_samples must be a nonnegative integer")

        if type(volume_hit_only) is not bool:
            raise TypeError("volume_hit_only must be a boolean")

        self.epsilon = epsilon
        self.correction_samples = correction_samples
        self.volume_hit_only = volume_hit_only


    def zero_loss(self, aggregations, coordinates, means, scales, quaternions,
                  generator=None):
        zero = (means.sum() + scales.sum() + quaternions.sum()) * 0

        return zero, zero, zero, zero


    def forward(self, aggregations, coordinates, means, scales, quaternions, generator=None):
        volumes = []
        sparse_terms = []
        corrections = []

        for result, points, sample_means, sample_scales, sample_quaternions in zip(
            aggregations, coordinates, means, scales, quaternions,
        ):
            if points.shape[0] == 0:
                zero = (
                    result.densities.sum() + sample_means.sum() * 0
                    + sample_scales.sum() * 0 + sample_quaternions.sum() * 0
                )
                volumes.append(zero)
                sparse_terms.append(zero)
                corrections.append(zero)

                continue

            with torch.autocast(device_type=points.device.type, enabled=False):
                log_b = (result.densities.float() + self.epsilon).log()

                if self.volume_hit_only:
                    hit_scales = sample_scales[result.gaussian_indices.unique()].float()
                    volume = (
                        torch.logsumexp(hit_scales.log().sum(-1), dim=0)
                        if hit_scales.shape[0] else log_b.new_tensor(math.log(self.epsilon))
                    )
                else:
                    volume = torch.logsumexp(sample_scales.float().log().sum(-1), dim=0)

                sparse = -log_b.mean()
                correction = log_b.new_zeros(())

                if self.correction_samples > 0:
                    count = min(self.correction_samples, points.shape[0])
                    indices = torch.randperm(
                        points.shape[0], device=points.device, generator=generator,
                    )[:count]
                    sampled = points[indices].float()
                    rotations = quaternion_to_matrix(sample_quaternions.float())
                    delta = sampled[:, None] - sample_means.float()[None]
                    local = torch.einsum("pgi,gij->pgj", delta, rotations)
                    log_kernel = -0.5 * (
                        local / sample_scales.float()[None]
                    ).square().sum(-1)
                    log_D = torch.logsumexp(log_kernel, dim=-1)
                    correction = -(log_D - log_b[indices]).mean()

            volumes.append(volume)
            sparse_terms.append(sparse)
            corrections.append(correction)

        loss_volume = torch.stack(volumes).mean()
        loss_sparse = torch.stack(sparse_terms).mean()
        loss_correction = torch.stack(corrections).mean()

        return (
            loss_volume + loss_sparse + loss_correction,
            loss_volume, loss_sparse, loss_correction,
        )
