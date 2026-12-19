"""Decode Fourier-encoded query coordinates conditioned on Gaussian features."""
import math

import torch
from torch import nn

from .positional_encoding import frequency_bands



class ResnetBlockFC(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()

        self.fc_0 = nn.Linear(dim, hidden_dim)
        self.actvn = nn.ReLU(inplace=True)
        self.fc_1 = nn.Linear(hidden_dim, dim)


    def forward(self, x):

        return x + self.fc_1(self.actvn(self.fc_0(x)))


class PointDecoder(nn.Module):
    """Encode normalized XYZ with the same Fourier bands on all three axes."""

    def __init__(
        self,
        feature_dim,
        num_classes,
        coordinate_scale,
        voxel_size,
        num_blocks=5,
    ):
        super().__init__()

        if not math.isfinite(voxel_size) or voxel_size <= 0:
            raise ValueError("voxel_size must be positive and finite")
        if not math.isfinite(coordinate_scale) or coordinate_scale < 2 * voxel_size:
            raise ValueError("coordinate_scale must be finite and span at least two voxels")

        self.coordinate_scale = coordinate_scale
        # One cycle across the normalized unit interval, down to two voxels per cycle.
        max_frequency = coordinate_scale / (2 * voxel_size)
        count = 8
        self.register_buffer(
            "frequencies", frequency_bands(count, 1.0, max_frequency), persistent=False,
        )
        pe_dim = 3 + 6 * count

        hidden_dim = min(num_classes, 64)
        self.proj_pts = nn.Linear(pe_dim, feature_dim)
        self.list_scale_shift = nn.ModuleList([
            nn.Linear(feature_dim, 2 * feature_dim) for _ in range(num_blocks)
        ])
        self.resblk_list = nn.ModuleList([
            ResnetBlockFC(feature_dim, hidden_dim) for _ in range(num_blocks)
        ])
        self.proj_out = nn.Linear(feature_dim, num_classes)


    def encode_points(self, points):
        # FP32 for accurate high-frequency sin/cos
        points = points.float() / self.coordinate_scale
        angles = points.unsqueeze(-1) * self.frequencies
        fourier = torch.cat((angles.sin(), angles.cos()), dim=-1)

        return torch.cat((points, fourier.flatten(-2)), dim=-1)


    def forward(self, points, features):
        pe = self.encode_points(points).to(dtype=features.dtype)
        x = self.proj_pts(pe)

        for condition, block in zip(self.list_scale_shift, self.resblk_list):
            scale, shift = condition(features).chunk(2, dim=-1)
            x = block(x * (scale + 1) + shift)

        return self.proj_out(x)
