from pathlib import Path
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
from ..registry import DATASETS
from .common import (
    collate_scene_samples,
    load_image,
    transform_points,
    voxel_coordinates,
)
from .spec import DatasetSpec



CLASS_NAMES = (
    "empty",
    "ceiling",
    "floor",
    "wall",
    "window",
    "chair",
    "bed",
    "sofa",
    "table",
    "tvs",
    "furniture",
    "objects",
    "unknown",
)


@DATASETS.register(name="ScanNet")
class ScanNet(Dataset):
    spec = DatasetSpec(CLASS_NAMES, ignore_idx=12)
    voxel_size = 0.08
    grid_size = (60, 60, 36)

    def __init__(self, root, split="train", image_size=(518, 686),
                 depth_range=(0.1, 6.9), subset="base",
                 random_offset=False, color_jitter=None,
                 horizontal_flip_probability=0.0):
        self.root = Path(root)
        self.split = "test" if split == "val" else split
        self.image_size = tuple(image_size)
        self.depth_range = tuple(depth_range)

        suffix = {"base": "", "mini": "_mini"}[subset]
        list_path = self.root / f"{self.split}{suffix}_final.txt"
        self.samples = [self.root / line for line in list_path.read_text().splitlines()]

        training = split == "train"
        self.random_offset = bool(random_offset and training)
        self.color_jitter = color_jitter if training else None
        self.horizontal_flip_probability = (
            float(horizontal_flip_probability) if training else 0.0
        )

    def __len__(self):

        return len(self.samples)


    def __getitem__(self, index):
        sample = self._get_item(index)

        while sample["density_coordinates"].numel() == 0:
            sample = self._get_item(torch.randint(len(self.samples), ()).item())

        return sample


    def _get_item(self, index):
        sample_path = self.samples[index]

        with sample_path.open("rb") as stream:
            data = pickle.load(stream)

        relative_name = sample_path.with_suffix("").relative_to(
            self.root / "gathered_data"
        )
        image_path = self.root / "posed_images" / relative_name.with_suffix(".jpg")
        image, source_size = load_image(
            image_path,
            self.image_size,
            self.color_jitter,
        )

        T_cam__world = torch.linalg.inv(torch.as_tensor(
            np.asarray(data["cam_pose"]),
            dtype=torch.float32,
        ))
        origin_world = torch.as_tensor(data["voxel_origin"], dtype=torch.float32)
        dense_voxgrid = torch.from_numpy(
            np.moveaxis(np.asarray(data["target_1_4"]), 0, 1).astype(np.int64, copy=True)
        )
        dense_voxgrid[dense_voxgrid == 255] = 0
        dense_voxgrid[dense_voxgrid > self.spec.ignore_idx] = self.spec.ignore_idx

        labels = dense_voxgrid.flatten()
        coordinates_world = voxel_coordinates(
            torch.ones_like(dense_voxgrid, dtype=torch.bool).nonzero(),
            origin_world, self.voxel_size, random_offset=self.random_offset,
        )
        points = transform_points(T_cam__world, coordinates_world)

        # Compute visibility before reflecting the scene, as in the training loader.
        height, width = self.image_size
        intrinsics = torch.tensor(np.asarray(data["intrinsic"])[:3, :3], dtype=torch.float32)
        intrinsics[0] *= width / source_size[1]
        intrinsics[1] *= height / source_size[0]
        depth = points[:, 2]
        in_range = (depth >= self.depth_range[0]) & (depth <= self.depth_range[1])
        x, y, z = points[in_range].unbind(-1)
        u = x * intrinsics[0, 0] / z + intrinsics[0, 2]
        v = y * intrinsics[1, 1] / z + intrinsics[1, 2]
        visible = in_range.clone()
        visible[in_range] = (u >= 0) & (u < width) & (v >= 0) & (v < height)

        if torch.rand(()).item() < self.horizontal_flip_probability:
            image = image.flip(-1)
            intrinsics[0, 2] = width - intrinsics[0, 2] - 1
            points[:, 0].neg_()

        density_coordinates = points[labels > 0]
        semantic_coordinates = points[visible]
        semantic_labels = labels[visible]

        return {
            "images": image.unsqueeze(0),
            "intrinsics": intrinsics.unsqueeze(0),
            "T_scene__cam": torch.eye(4).unsqueeze(0),
            "semantic_coordinates": semantic_coordinates,
            "semantic_labels": semantic_labels,
            "density_coordinates": density_coordinates,
            "sample_id": str(relative_name),
            "metadata": {
                "image_path": str(image_path),
                "voxel_path": str(sample_path),
            },
        }

    collate_fn = staticmethod(collate_scene_samples)
