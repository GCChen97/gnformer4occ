import math
import torch
from torch import nn
from ..registry import POSITION_ENCODINGS



def frequency_bands(count, frequency_min=1.0, frequency_max=100.0, coordinate_scale=1.0):
    if not isinstance(count, int) or count <= 0:
        raise ValueError("frequency count must be a positive integer")

    if not all(math.isfinite(v) for v in (frequency_min, frequency_max, coordinate_scale)):
        raise ValueError("frequency parameters must be finite")

    if frequency_min <= 0 or frequency_max < frequency_min or coordinate_scale <= 0:
        raise ValueError("Require 0 < frequency_min <= frequency_max and coordinate_scale > 0")

    bands = torch.logspace(math.log10(frequency_min), math.log10(frequency_max), count)
    return bands * 2 * math.pi / coordinate_scale


@POSITION_ENCODINGS.register
class SharedRoPE(nn.Module):
    """One spectrum shared across all axes; XYZ never have separate spectra.

    axis layout concatenates each axis's rotary pairs (original MRoPE).
    interleaved layout cycles axes per pair and uses the entire head by default.
    """
    def __init__(self, head_dim, coordinate_dim, frequency_min=1.0,
                 frequency_max=100.0, coordinate_scale=1.0,
                 num_frequencies=None, layout="axis"):
        super().__init__()

        if layout not in ("axis", "interleaved") or coordinate_dim not in (3, 6):
            raise ValueError("SharedRoPE requires layout axis/interleaved and coordinate_dim 3/6")

        count = num_frequencies if num_frequencies is not None else head_dim // (2 * coordinate_dim if layout == "axis" else 2)
        self.coordinate_dim = coordinate_dim
        self.layout = layout
        self.register_buffer("frequencies", frequency_bands(count, frequency_min, frequency_max, coordinate_scale))
        self.register_buffer("axis_indices", torch.arange(count) % coordinate_dim, persistent=False)
        self.rotary_dim = 2 * count * (coordinate_dim if layout == "axis" else 1)

        if self.rotary_dim > head_dim:
            raise ValueError("Rotary dimensions exceed attention head dimension")


    def forward(self, tokens, positions):
        # tokens [B,N,H,D]; positions [B,N,C]. Compute angles in float32.
        if positions.shape[-1] != self.coordinate_dim:
            raise ValueError("Position dimensionality does not match RoPE")

        if self.layout == "axis":
            theta = (positions.float()[..., :, None] * self.frequencies).flatten(-2)
        else:
            theta = positions.float()[..., self.axis_indices] * self.frequencies

        theta = theta.repeat_interleave(2, -1).unsqueeze(-2)
        rotated, tail = tokens[..., :self.rotary_dim], tokens[..., self.rotary_dim:]
        pairs = rotated.unflatten(-1, (-1, 2))
        perpendicular = torch.stack((-pairs[..., 1], pairs[..., 0]), -1).flatten(-2)
        encoded = (rotated * theta.cos() + perpendicular * theta.sin()).to(tokens.dtype)

        return torch.cat((encoded, tail), -1)
