import math
import torch
from torch import nn



def embedding_mlp(input_dim, dim, loops=1, inner=1):
    layers = []

    for _ in range(loops):
        for _ in range(inner):
            layers.extend((nn.Linear(input_dim, dim), nn.ReLU(inplace=True)))
            input_dim = dim

        layers.append(nn.LayerNorm(dim))

    return nn.Sequential(*layers)


class GaussianDeltaDecoder(nn.Module):
    def __init__(self, dim, output_dim, layer_scale):
        super().__init__()
        self.layers = nn.Sequential(
            embedding_mlp(dim, dim, loops=2),
            nn.Linear(dim, output_dim),
        )
        self.scale = nn.Parameter(torch.full((output_dim,), layer_scale))


    def forward(self, features):

        return self.layers(features) * self.scale


class GaussianDecoder(nn.Module):
    """Decode refined Gaussian features into per-stage parameter increments."""
    def __init__(self, dim, num_updates, output_dim=12, layer_scale=0.01):
        super().__init__()

        if type(num_updates) is not int or num_updates <= 0:
            raise ValueError("num_updates must be a positive integer")

        if type(output_dim) is not int or output_dim <= 0:
            raise ValueError("output_dim must be a positive integer")

        if not math.isfinite(layer_scale) or layer_scale <= 0:
            raise ValueError("layer_scale must be finite and positive")

        self.stages = nn.ModuleList([
            GaussianDeltaDecoder(dim, output_dim, layer_scale)
            for _ in range(num_updates)
        ])


    def forward(self, features, stage):

        return self.stages[stage](features)
