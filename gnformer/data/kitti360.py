from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from ..registry import DATASETS
from .common import (
    collate_scene_samples,
    load_image,
    resize_intrinsics,
    transform_points,
    voxel_coordinates,
)
from .spec import DatasetSpec



CLASS_NAMES = (
    "unlabeled",
    "car",
    "bicycle",
    "motorcycle",
    "truck",
    "other-vehicle",
    "person",
    "road",
    "parking",
    "sidewalk",
    "other-ground",
    "building",
    "fence",
    "vegetation",
    "terrain",
    "pole",
    "traffic-sign",
    "other-structure",
    "other-object",
    "ignored",
)

SPLITS = {
    "train": (
        "2013_05_28_drive_0004_sync",
        "2013_05_28_drive_0000_sync",
        "2013_05_28_drive_0010_sync",
        "2013_05_28_drive_0002_sync",
        "2013_05_28_drive_0003_sync",
        "2013_05_28_drive_0005_sync",
        "2013_05_28_drive_0007_sync",
    ),
    "val": ("2013_05_28_drive_0006_sync",),
    "test": ("2013_05_28_drive_0009_sync",),
}
SPLITS["trainval"] = SPLITS["train"] + SPLITS["val"]

K = torch.tensor([
    [552.554261, 0.0, 682.049453],
    [0.0, 552.554261, 238.769549],
    [0.0, 0.0, 1.0],
])
_CAM_TO_LIDAR = np.array([
    [0.04307104361, -0.08829286498, 0.995162929, 0.8043914418],
    [-0.999004371, 0.007784614041, 0.04392796942, 0.2993489574],
    [-0.01162548558, -0.9960641394, -0.08786966659, -0.1770225824],
    [0.0, 0.0, 0.0, 1.0],
])

T_CAM__LIDAR = torch.from_numpy(np.linalg.inv(_CAM_TO_LIDAR)).float()


def _density_mask(labels, ignore_idx, ignore_ratio):
    occupied = (labels > 0) & (labels < ignore_idx)
    ignored = labels == ignore_idx
    count = int(occupied.sum())
    limit = round(ignore_ratio * count)

    if ignore_ratio <= 0 or not count or ignored.sum() <= limit:
        return labels > 0

    candidates = ignored.flatten().nonzero().flatten()
    selected = candidates[torch.randperm(len(candidates))[:limit]]
    occupied.view(-1)[selected] = True

    return occupied


@DATASETS.register(name="KITTI360")
class KITTI360(Dataset):
    spec = DatasetSpec(CLASS_NAMES, ignore_idx=19)
    voxel_size = 0.2
    voxel_origin = torch.tensor((0.0, -25.6, -2.0))
    grid_size = (256, 256, 32)

    def __init__(self, root, split="train", image_size=(336, 1218),
                 random_offset=False, color_jitter=None,
                 horizontal_flip_probability=0.0, density_ignore_ratio=4.0):
        self.root = Path(root)
        self.split = split
        self.image_size = tuple(image_size)
        self.density_ignore_ratio = density_ignore_ratio
        self.samples = []

        for sequence in SPLITS[split]:
            voxel_dir = self.root / "data_2d_raw" / sequence / "voxels"

            for voxel_path in sorted(voxel_dir.glob("*.bin")):
                self.samples.append((sequence, voxel_path.stem))

        training = "train" in split
        self.random_offset = bool(random_offset and training)
        self.color_jitter = color_jitter if training else None
        self.horizontal_flip_probability = (
            float(horizontal_flip_probability) if training else 0.0
        )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):
        sequence, frame_id = self.samples[index]
        label_path = (
            self.root / "preprocess" / "labels"
            / sequence / f"{frame_id}_1_1.npy"
        )
        dense_voxgrid = torch.from_numpy(
            np.load(label_path).astype(np.int64, copy=True)
        )
        dense_voxgrid[dense_voxgrid == 255] = self.spec.ignore_idx
        dense_voxgrid[dense_voxgrid > self.spec.ignore_idx] = self.spec.ignore_idx

        mask_query = dense_voxgrid != self.spec.ignore_idx
        mask_density = _density_mask(
            dense_voxgrid, self.spec.ignore_idx, self.density_ignore_ratio,
        )
        mask_coordinates = mask_query | mask_density
        points_lidar = voxel_coordinates(
            mask_coordinates.nonzero(), self.voxel_origin, self.voxel_size,
            random_offset=self.random_offset,
        )
        points = transform_points(T_CAM__LIDAR, points_lidar)
        flip_horizontal = torch.rand(()).item() < self.horizontal_flip_probability
        if flip_horizontal:
            points[:, 0].neg_()

        semantic_coordinates = points[mask_query[mask_coordinates]]
        semantic_labels = dense_voxgrid[mask_query]
        density_coordinates = points[mask_density[mask_coordinates]]

        image_path = (
            self.root / "data_2d_raw" / sequence
            / "image_00" / "data_rect" / f"{frame_id}.png"
        )
        image, source_size = load_image(
            image_path,
            self.image_size,
            self.color_jitter,
            flip_horizontal=flip_horizontal,
        )
        intrinsics = resize_intrinsics(
            K,
            source_size,
            self.image_size,
            flip_horizontal=flip_horizontal,
        ).unsqueeze(0)

        return {
            "images": image.unsqueeze(0),
            "intrinsics": intrinsics,
            "T_scene__cam": torch.eye(4).unsqueeze(0),
            "semantic_coordinates": semantic_coordinates,
            "semantic_labels": semantic_labels,
            "density_coordinates": density_coordinates,
            "sample_id": f"{sequence}/{frame_id}",
            "metadata": {
                "image_path": str(image_path),
                "voxel_path": str(label_path),
                "sequence": sequence,
                "frame_id": frame_id,
            },
        }

    collate_fn = staticmethod(collate_scene_samples)
