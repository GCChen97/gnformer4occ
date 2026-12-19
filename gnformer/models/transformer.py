"""GNFormer Gaussian refiner attention; SDPA selects the device backend."""
import torch
from torch import nn
from torch.nn import functional as F



class DropPath(nn.Module):
    def __init__(self, probability=0.0):
        super().__init__()

        if not 0 <= probability < 1:
            raise ValueError("drop_path must be in [0,1)")

        self.probability = probability


    def forward(self, x):
        if not self.training or self.probability == 0:

            return x

        keep = 1 - self.probability

        return x * x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep) / keep


class Attention(nn.Module):
    def __init__(self, dim, num_heads, position_encoding, cross=False, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.cross = cross

        if cross:
            self.q = nn.Linear(dim, dim, bias=False)
            self.kv = nn.Linear(dim, 2 * dim, bias=False)
        else:
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)

        self.q_norm = nn.LayerNorm(dim // num_heads, eps=1e-6, elementwise_affine=False)
        self.k_norm = nn.LayerNorm(dim // num_heads, eps=1e-6, elementwise_affine=False)
        self.position_encoding = position_encoding
        self.scale = (dim // num_heads) ** -0.5

        self.dropout = dropout
        self.proj = nn.Linear(dim, dim)


    def forward(self, x, xpos, y=None, ypos=None):
        # Preserve the original head-major packed qkv interpretation.
        if self.cross:
            q = self.q(x).unflatten(-1, (self.num_heads, -1))
            k, v = self.kv(y).unflatten(-1, (self.num_heads, -1)).chunk(2, -1)
        else:
            q, k, v = self.qkv(x).unflatten(-1, (self.num_heads, -1)).chunk(3, -1)
            ypos = xpos

        q = self.position_encoding(self.q_norm(q), xpos)
        k = self.position_encoding(self.k_norm(k), ypos)
        output = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            dropout_p=self.dropout if self.training else 0.0, scale=self.scale,
        )

        return self.proj(output.transpose(1, 2).flatten(-2))


class GatedFFN(nn.Module):
    """GELU-gated feed-forward layer for the Gaussian refiner."""
    def __init__(self, dim, dropout):
        super().__init__()
        hidden = int(4 * dim * 2 / 3)
        self.input = nn.Linear(dim, 2 * hidden)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, dim)


    def forward(self, x):
        a, b = self.input(x).chunk(2, -1)

        return self.output(self.dropout(F.gelu(a) * b))


class DecoderBlock(nn.Module):
    """Gaussian attention with optional image feature updates."""
    def __init__(self, dim, num_heads, self_position, cross_position,
                 update_imgfeat=True, attn_dropout=0.0, ffn_dropout=0.0, drop_path=0.0):
        super().__init__()
        self.update_imgfeat = update_imgfeat
        self.drop = DropPath(drop_path)

        self.self_norm = nn.LayerNorm(dim, eps=1e-6)
        self.self_attention = Attention(dim, num_heads, self_position, dropout=attn_dropout)
        self.self_scale = nn.Parameter(torch.ones(dim))

        self.cross_query_norm = nn.LayerNorm(dim, eps=1e-6)
        self.cross_image_norm = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attention = Attention(dim, num_heads, cross_position, cross=True, dropout=attn_dropout)
        self.cross_scale = nn.Parameter(torch.ones(dim))

        if update_imgfeat:
            self.reverse_image_norm = nn.LayerNorm(dim, eps=1e-6)
            self.reverse_gaussian_norm = nn.LayerNorm(dim, eps=1e-6)
            self.reverse_attention = Attention(dim, num_heads, cross_position, cross=True, dropout=attn_dropout)
            self.reverse_scale = nn.Parameter(torch.ones(dim))

            self.image_ffn_norm = nn.LayerNorm(dim, eps=1e-6)
            self.image_ffn = GatedFFN(dim, ffn_dropout)
            self.image_ffn_scale = nn.Parameter(torch.ones(dim))

        self.gaussian_ffn_norm = nn.LayerNorm(dim, eps=1e-6)
        self.gaussian_ffn = GatedFFN(dim, ffn_dropout)
        self.gaussian_ffn_scale = nn.Parameter(torch.ones(dim))


    def forward(self, x, y, xyz, directions, rays):
        x = x + self.drop(
            self.self_scale * self.self_attention(self.self_norm(x), xyz)
        )
        x = x + self.drop(
            self.cross_scale * self.cross_attention(
                self.cross_query_norm(x),
                directions,
                self.cross_image_norm(y),
                rays,
            )
        )

        if self.update_imgfeat:
            y = y + self.drop(
                self.reverse_scale * self.reverse_attention(
                    self.reverse_image_norm(y),
                    rays,
                    self.reverse_gaussian_norm(x),
                    directions,
                )
            )
            y = y + self.drop(
                self.image_ffn_scale * self.image_ffn(self.image_ffn_norm(y))
            )

        x = x + self.drop(
            self.gaussian_ffn_scale * self.gaussian_ffn(self.gaussian_ffn_norm(x))
        )

        return x, y
