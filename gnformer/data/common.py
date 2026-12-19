from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
import torch
from .batch import SceneBatch



IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)

T_cam__flipped_cam = torch.diag(torch.tensor((-1.0, 1.0, 1.0, 1.0)))


def _color_jitter(image, strengths):
    transforms = (
        (ImageEnhance.Brightness, strengths[0]),
        (ImageEnhance.Contrast, strengths[1]),
        (ImageEnhance.Color, strengths[2]),
    )

    for index in torch.randperm(len(transforms)).tolist():
        transform, strength = transforms[index]
        factor = 1.0 + (torch.rand(()).item() * 2.0 - 1.0) * strength
        image = transform(image).enhance(factor)

    return image


def load_image(path, image_size, color_jitter=None, *, flip_horizontal=False):
    with Image.open(Path(path)) as source:
        image = source.convert("RGB")

    width, height = image.size

    if flip_horizontal:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    if color_jitter is not None:
        image = _color_jitter(image, color_jitter)

    target_height, target_width = image_size

    if image.size != (target_width, target_height):
        image = image.resize((target_width, target_height), Image.Resampling.BICUBIC)

    image = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True))
    image = image.permute(2, 0, 1).float().div_(255.0)
    image = image.sub_(IMAGENET_MEAN).div_(IMAGENET_STD)

    return image, (height, width)


def resize_intrinsics(intrinsics, source_size, target_size, *, flip_horizontal=False):
    source_height, source_width = source_size
    target_height, target_width = target_size
    intrinsics = torch.as_tensor(intrinsics, dtype=torch.float32).clone()

    if flip_horizontal:
        # Outdoor datasets mirror the original image before resizing it.
        intrinsics[0, 2] = source_width - intrinsics[0, 2] - 1

    intrinsics[0] *= target_width / intrinsics.new_tensor(source_width)
    intrinsics[1] *= target_height / intrinsics.new_tensor(source_height)

    return intrinsics


def voxel_coordinates(indices, origin, voxel_size, *, random_offset=False):
    centers = origin + (indices.float() + 0.5) * voxel_size

    if random_offset:
        centers += (torch.rand_like(centers) - 0.5) * voxel_size

    return centers


def transform_points(T_target__current, points_current):

    return points_current.contiguous() @ T_target__current[:3, :3].T + T_target__current[:3, 3]


def flip_scene(T_scene__cam, coordinates, T_flipped_scene__scene):
    T_scene__cam = (
        T_flipped_scene__scene @ T_scene__cam @ T_cam__flipped_cam.to(T_scene__cam)
    )
    coordinates = transform_points(T_flipped_scene__scene, coordinates)

    return T_scene__cam, coordinates


def collate_scene_samples(samples):

    return SceneBatch(
        images=torch.stack([sample["images"] for sample in samples]),
        intrinsics=torch.stack([sample["intrinsics"] for sample in samples]),
        T_scene__cam=torch.stack([sample["T_scene__cam"] for sample in samples]),
        semantic_coordinates=[sample["semantic_coordinates"] for sample in samples],
        semantic_labels=[sample["semantic_labels"] for sample in samples],
        density_coordinates=[sample["density_coordinates"] for sample in samples],
        sample_ids=[sample["sample_id"] for sample in samples],
        metadata=[sample.get("metadata", {}) for sample in samples],
        T_global__scene=(
            torch.stack([sample["T_global__scene"] for sample in samples])
            if "T_global__scene" in samples[0] else None
        ),
    )
