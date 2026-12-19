import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from ..registry import POSITION_ENCODINGS
from .gaussian_decoder import embedding_mlp
from .transformer import DecoderBlock



class CameraEmbedder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.intrinsics = embedding_mlp(4, dim)
        self.extrinsics = embedding_mlp(12, dim)
        self.output = embedding_mlp(dim, dim)


    def forward(self, normalized_intrinsics, T_scene__cam):
        intrinsics = normalized_intrinsics[..., [0, 0, 1, 1], [0, 2, 1, 2]]
        extrinsics = T_scene__cam[..., :3, :].flatten(-2)

        return self.output(self.intrinsics(intrinsics) + self.extrinsics(extrinsics))


class GaussianEmbedder(nn.Module):
    def __init__(self, dim, parameter_dims):
        super().__init__()
        self.parameter_dims = tuple(parameter_dims)
        self.parameter_embeddings = nn.ModuleList([
            embedding_mlp(size, dim, loops=2) for size in self.parameter_dims
        ])
        self.output = embedding_mlp(dim, dim, loops=2)


    def forward(self, raw_gaussians):
        embeddings = [
            layer(part)
            for layer, part in zip(
                self.parameter_embeddings,
                raw_gaussians.split(self.parameter_dims, -1),
            )
        ]

        return self.output(sum(embeddings))


class GaussianRefiner(nn.Module):
    """Refine Gaussian features through image/Gaussian Transformer stages."""
    def __init__(self, dim, num_heads, num_updates=4, blocks_per_update=3,
                 cross_coordinate_dim=6, self_position=None, cross_position=None,
                 attn_dropout=0.0, ffn_dropout=0.0, drop_path=0.0,
                 gradient_checkpointing=False, update_imgfeat=True, checkpoint_blocks=None):
        super().__init__()

        for key, value in dict(
            dim=dim,
            num_heads=num_heads,
            num_updates=num_updates,
            blocks_per_update=blocks_per_update,
        ).items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")

        if dim % num_heads or cross_coordinate_dim not in (3, 6):
            raise ValueError("dim must divide into heads; cross_coordinate_dim must be 3 or 6")

        if not 0 <= attn_dropout < 1 or not 0 <= ffn_dropout < 1:
            raise ValueError("Dropout probabilities must be in [0,1)")

        self.dim = dim
        self.num_updates = num_updates
        depth = num_updates * blocks_per_update

        if checkpoint_blocks is not None and (
            type(checkpoint_blocks) is not int or not 0 <= checkpoint_blocks <= depth
        ):
            raise ValueError(f"checkpoint_blocks must be an integer in [0,{depth}]")

        self.checkpoint_blocks = depth if checkpoint_blocks is None else checkpoint_blocks
        self.gradient_checkpointing = gradient_checkpointing or checkpoint_blocks is not None

        self.cross_coordinate_dim = cross_coordinate_dim
        self.stages = nn.ModuleList()

        for stage in range(num_updates):
            blocks = nn.ModuleList()

            for index in range(blocks_per_update):
                self_encoding = POSITION_ENCODINGS.build(
                    self_position,
                    head_dim=dim // num_heads,
                    coordinate_dim=3,
                )
                cross_encoding = POSITION_ENCODINGS.build(
                    cross_position,
                    head_dim=dim // num_heads,
                    coordinate_dim=cross_coordinate_dim,
                )
                blocks.append(DecoderBlock(
                    dim,
                    num_heads,
                    self_encoding,
                    cross_encoding,
                    update_imgfeat=(
                        update_imgfeat and not (
                            stage == num_updates - 1
                            and index == blocks_per_update - 1
                        )
                    ),
                    attn_dropout=attn_dropout,
                    ffn_dropout=ffn_dropout,
                    drop_path=drop_path,
                ))

            self.stages.append(blocks)


    def forward(self, gaussian_features, image_features, gaussians, rays, stage):
        positions = gaussians["means"]
        directions = F.normalize(positions, dim=-1)

        if self.cross_coordinate_dim == 6:
            directions = torch.cat((directions, torch.zeros_like(directions)), -1)

        blocks = self.stages[stage]
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        checkpoint_limit = self.checkpoint_blocks if recompute else 0

        for index, block in enumerate(blocks, start=stage * len(blocks)):
            arguments = (
                gaussian_features,
                image_features,
                positions,
                directions,
                rays,
            )

            if index < checkpoint_limit:
                gaussian_features, image_features = checkpoint(
                    block,
                    *arguments,
                    use_reentrant=False,
                )
            else:
                gaussian_features, image_features = block(*arguments)

        return gaussian_features, image_features
