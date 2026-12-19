"""DINOv2 feature extraction and pretrained checkpoint adapters."""
from collections.abc import Mapping
from pathlib import Path
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from dinov2.models.vision_transformer import DinoVisionTransformer
from ...registry import ENCODERS
from ..backbones import BaseWrapper



SPECS = {"vits": (384, 12, 6), "vitb": (768, 12, 12),
         "vitl": (1024, 24, 16), "vitg": (1536, 40, 24)}
PREFIXES = {"dinov2": "", "depth_anything_v2": "pretrained.",
            "vggt": "aggregator.patch_embed.", "pi3": "encoder."}


def extract_backbone_weights(checkpoint, source, state_dict_key=None, prefix=None):
    """Container key and optional prefix are explicit; no filename heuristics."""

    if source not in PREFIXES:
        raise ValueError(f"Unsupported DINOv2 weight source {source!r}; choices: {sorted(PREFIXES)}")

    if state_dict_key is not None:
        if not isinstance(checkpoint, Mapping) or state_dict_key not in checkpoint:
            raise ValueError(f"Checkpoint does not contain {state_dict_key!r}")

        checkpoint = checkpoint[state_dict_key]

    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint state must be a mapping")

    prefix = PREFIXES[source] if prefix is None else prefix
    weights = {key[len(prefix):]: value for key, value in checkpoint.items()
               if isinstance(key, str) and key.startswith(prefix) and isinstance(value, torch.Tensor)}

    if not weights:
        raise ValueError(f"No tensors found for source {source!r}, prefix {prefix!r}")

    return weights


@ENCODERS.register
class DINOv2Encoder(BaseWrapper):
    patch_size = 14

    def __init__(self, module, layers, variant="vitb", num_register_tokens=0,
                 interpolate_antialias=False, interpolate_offset=0.1,
                 checkpoint_blocks=0, freeze=False):
        super().__init__(module, layers)

        if module != "backbone.encoder":
            raise ValueError("DINOv2Encoder module must be backbone.encoder")

        if variant not in SPECS:
            raise ValueError(f"variant must be one of {sorted(SPECS)}")

        if type(num_register_tokens) is not int or num_register_tokens not in (0, 4):
            raise ValueError("num_register_tokens must be 0 or 4")

        dim, depth, heads = SPECS[variant]

        if max(self.layers) >= depth:
            raise ValueError("layers exceed encoder depth")

        if type(checkpoint_blocks) is not int or not 0 <= checkpoint_blocks <= depth:
            raise ValueError(f"checkpoint_blocks must be an integer in [0,{depth}]")

        if not isinstance(interpolate_offset, (int, float)) or not 0 <= interpolate_offset < 1:
            raise ValueError("interpolate_offset must be in [0,1)")

        self.backbone = DinoVisionTransformer(
            img_size=518,
            patch_size=self.patch_size,
            embed_dim=dim,
            depth=depth,
            num_heads=heads,
            init_values=1.0,
            ffn_layer="swiglufused" if variant == "vitg" else "mlp",
            block_chunks=0,
            num_register_tokens=num_register_tokens,
            interpolate_antialias=interpolate_antialias,
            interpolate_offset=interpolate_offset,
        )
        self.backbone.mask_token.requires_grad_(False)
        self.backbone.cls_token.register_hook(self._token_gradient)

        if self.backbone.register_tokens is not None:
            self.backbone.register_tokens.register_hook(self._token_gradient)

        self.checkpoint_blocks = checkpoint_blocks
        self.freeze = freeze
        self.output_dim = dim
        self.load_report = None
        self.pruned = False

        if freeze:
            self.backbone.requires_grad_(False)
            self.eval()


    def train(self, mode=True):

        return super().train(mode and not self.freeze)


    @staticmethod
    def _token_gradient(gradient):

        return gradient.clone(memory_format=torch.contiguous_format)


    def load_pretrained(self, path, source, format="torch", state_dict_key=None, prefix=None):
        if self.pruned:
            raise RuntimeError("Load the checkpoint before pruning the backbone")

        path = Path(path).expanduser()

        if format == "safetensors":
            from safetensors.torch import load_file
            state = load_file(str(path), device="cpu")
        elif format == "torch":
            state = torch.load(path, map_location="cpu", weights_only=True)
        else:
            raise ValueError("pretrained.format must be torch or safetensors")

        weights = extract_backbone_weights(state, source, state_dict_key, prefix)
        expected = self.backbone.state_dict()
        # mask_token is never used for inference/occupancy inputs and may be omitted.
        missing = sorted(expected.keys() - weights.keys() - {"mask_token"})
        unexpected = sorted(weights.keys() - expected.keys())
        mismatched = {k: (tuple(weights[k].shape), tuple(expected[k].shape))
                      for k in weights.keys() & expected.keys() if weights[k].shape != expected[k].shape}

        if missing or unexpected or mismatched:
            raise ValueError(f"DINOv2 checkpoint mismatch: missing={missing}, unexpected={unexpected}, shapes={mismatched}")

        self.backbone.load_state_dict(weights, strict=False)
        self.load_report = {"source": source, "path": str(path), "loaded_tensors": len(weights),
                            "omitted_mask_token": "mask_token" not in weights}
        self.prune()

        return self.load_report


    def prune(self):
        if not self.pruned:
            last_layer = max(self.layers)
            self.backbone.blocks = nn.ModuleList(self.backbone.blocks[:last_layer + 1])
            self.backbone.n_blocks = last_layer + 1
            self.pruned = True

        return self


    def forward(self, images):
        """Return selected patch features in configured order, each [B,V*P,D]."""

        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("images must have shape [B,V,3,H,W]")

        if any(size <= 0 or size % self.patch_size for size in images.shape[-2:]):
            raise ValueError("Image dimensions must be positive multiples of 14")

        backbone = self.backbone
        x = backbone.prepare_tokens_with_masks(images.flatten(0, 1))
        features = {}

        for index, block in enumerate(backbone.blocks[:max(self.layers) + 1]):
            x = (checkpoint(block, x, use_reentrant=False)
                 if self.training and index < self.checkpoint_blocks and torch.is_grad_enabled() else block(x))

            if index in self.layers:
                normalized = backbone.norm(x)
                features[index] = normalized[:, 1 + backbone.num_register_tokens:]

        return [features[index].unflatten(0, images.shape[:2]).flatten(1, 2)
                for index in self.layers]
