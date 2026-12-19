import math
import torch
from torch import nn
from ..registry import MODELS, ENCODERS, INITIALIZERS
from .aggregation import GaussianAggregation
from .gaussian_decoder import GaussianDecoder, embedding_mlp
from .gaussian_refiner import CameraEmbedder, GaussianEmbedder, GaussianRefiner
from .geometry import compute_rays, normalize_intrinsics
from .gnfield import GaussianNeuralField
from .point_decoder import PointDecoder



class GNFormer(GaussianNeuralField):
    gaussian_parameter_dims = (3, 3, 4, 2)

    def __init__(self, backbone, initial_gaussians, gaussian_refiner,
                 gaussian_decoder, point_decoder, num_classes,
                 num_queries=1024, feature_dim=64, aggregation=None):
        super().__init__()

        if type(num_classes) is not int or num_classes < 2:
            raise ValueError(
                "num_classes must be an integer >= 2, including any ignore output channel"
            )

        if type(num_queries) is not int or num_queries <= 0:
            raise ValueError("num_queries must be a positive integer")

        if type(feature_dim) is not int or feature_dim <= 0:
            raise ValueError("feature_dim must be a positive integer")

        self.num_classes = num_classes
        self.num_queries = num_queries

        dim = gaussian_refiner["dim"]
        self.backbone = ENCODERS.build(backbone)

        if len(self.backbone.layers) != 1:
            raise ValueError("GNFormer requires exactly one backbone feature layer")

        self.patch_size = self.backbone.patch_size
        self.image_projection = nn.Linear(self.backbone.output_dim, dim)
        self.image_norm = nn.LayerNorm(dim, bias=False)
        self.camera_embedding = CameraEmbedder(dim)

        self._define_initial_gaussians(num_queries, **initial_gaussians)
        self.initial_gaussian_features = nn.Parameter(torch.empty(num_queries, dim))
        nn.init.normal_(self.initial_gaussian_features, std=dim**-0.4)
        self.gaussian_embedding = GaussianEmbedder(dim, self.gaussian_parameter_dims)

        self.gaussian_refiner = GaussianRefiner(**gaussian_refiner)
        self.gaussian_decoder = GaussianDecoder(
            dim=dim,
            num_updates=self.gaussian_refiner.num_updates,
            output_dim=sum(self.gaussian_parameter_dims),
            **gaussian_decoder,
        )

        self.field_feature_decoder = nn.Sequential(
            embedding_mlp(dim, dim, inner=2),
            nn.Linear(dim, feature_dim),
        )

        self.aggregation = GaussianAggregation(**(aggregation or {}))
        self.point_decoder = PointDecoder(
            feature_dim=feature_dim,
            num_classes=num_classes,
            **point_decoder,
        )
        self.point_decoder.compile()


    def _define_initial_gaussians(self, num_queries, initializer,
                                  initial_scale=1.0, min_scale=0.25,
                                  min_shape=0.9, initial_shape=1.0):
        values = (initial_scale, min_scale, min_shape, initial_shape)

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Gaussian scale and shape bounds must be finite")

        if not 0 <= min_scale < initial_scale:
            raise ValueError("Require 0 <= min_scale < initial_scale")

        if not 0 <= min_shape < initial_shape < 1.1:
            raise ValueError("Require 0 <= min_shape < initial_shape < 1.1")

        means = INITIALIZERS.build(initializer)(num_queries)
        scales = torch.full(
            (num_queries, 3),
            math.log(initial_scale - min_scale),
        )
        quaternions = torch.zeros(num_queries, 4)
        quaternions[:, 0] = 1
        shape_ratio = (initial_shape - min_shape) / (1.1 - min_shape)
        shape_ratio = min(max(shape_ratio, 1e-4), 1 - 1e-4)
        shapes = torch.full(
            (num_queries, 2),
            math.log(shape_ratio / (1 - shape_ratio)),
        )
        self.initial_raw_means = nn.Parameter(means.asinh())
        self.initial_raw_scales = nn.Parameter(scales)
        self.initial_raw_quaternions = nn.Parameter(quaternions)
        self.initial_raw_shapes = nn.Parameter(shapes)
        self.register_buffer("min_scale", torch.tensor(float(min_scale)))
        self.register_buffer("min_shape", torch.tensor(float(min_shape)))


    def _expand_initial_gaussians(self, batch_size):
        raw_gaussians = torch.cat((
            self.initial_raw_means,
            self.initial_raw_scales,
            self.initial_raw_quaternions,
            self.initial_raw_shapes,
        ), -1)

        return raw_gaussians[None].expand(batch_size, -1, -1).contiguous()


    def _activate_gaussians(self, raw_gaussians):
        means, scales, quaternions, shapes = raw_gaussians.split(
            self.gaussian_parameter_dims,
            -1,
        )

        return {
            "means": means.sinh(),
            "scales": scales.exp() + self.min_scale,
            "quaternions": quaternions,
            "shapes": (
                shapes.clamp(-9.21, 9.21).sigmoid()
                * (1.1 - self.min_shape)
                + self.min_shape
            ),
        }


    def compute_rays(self, image_size, intrinsics, T_scene__cam):
        """Independent geometry step; pass its result explicitly to forward."""

        return compute_rays(
            image_size,
            intrinsics,
            T_scene__cam,
            self.patch_size,
            self.gaussian_refiner.cross_coordinate_dim == 6,
        )


    def forward(self, images, intrinsics, T_scene__cam, rays):
        """Encode images and iteratively refine the Gaussian field parameters."""
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("images must have shape [B,V,3,H,W]")

        batch_size, num_views, _, height, width = images.shape

        if intrinsics.shape != (batch_size, num_views, 3, 3):
            raise ValueError("Camera matrices do not match the image batch")

        if T_scene__cam.shape != (batch_size, num_views, 4, 4):
            raise ValueError("Camera matrices do not match the image batch")

        expected = (
            batch_size,
            num_views * (height // self.patch_size) * (width // self.patch_size),
            self.gaussian_refiner.cross_coordinate_dim,
        )

        if rays.shape != expected:
            raise ValueError(f"rays shape must be {expected}; call compute_rays for this batch")

        patches = self.backbone(images)[0]
        image_features = self.image_norm(self.image_projection(patches))

        with torch.autocast(device_type=images.device.type, enabled=False):
            normalized_intrinsics = normalize_intrinsics(
                intrinsics,
                (height, width),
            )

        camera_features = self.camera_embedding(
            normalized_intrinsics,
            T_scene__cam.float(),
        )
        patches_per_view = (height // self.patch_size) * (width // self.patch_size)
        image_features = image_features + camera_features.repeat_interleave(patches_per_view, dim=1)
        raw_gaussians = self._expand_initial_gaussians(batch_size)
        gaussians = self._activate_gaussians(raw_gaussians)
        gaussian_features = (
            self.initial_gaussian_features[None].expand(batch_size, -1, -1)
            + self.gaussian_embedding(raw_gaussians)
        )

        for stage in range(self.gaussian_refiner.num_updates):
            gaussian_features, image_features = self.gaussian_refiner(
                gaussian_features,
                image_features,
                gaussians,
                rays,
                stage,
            )
            gaussian_delta = self.gaussian_decoder(gaussian_features, stage)
            raw_gaussians = raw_gaussians + gaussian_delta
            gaussians = self._activate_gaussians(raw_gaussians)

        gaussians["features"] = self.field_feature_decoder(gaussian_features)

        return gaussians


    def enable_compile(self, *, backend="inductor", fullgraph=False):
        """Compile the ray and image-to-Gaussian paths."""
        compile_kwargs = dict(backend=backend, fullgraph=fullgraph)
        self.compute_rays = torch.compile(self.compute_rays, **compile_kwargs)
        self.forward = torch.compile(
            self.forward,
            **compile_kwargs,
        )

        return self


@MODELS.register(name="GNFormer")
def build_gnformer(pretrained=None, load_pretrained=True, **model_options):
    model = GNFormer(**model_options)

    if pretrained is not None and load_pretrained:
        model.backbone.load_pretrained(**pretrained)
    else:
        model.backbone.prune()

    return model
