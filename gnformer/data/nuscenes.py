from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from ..models.geometry import quaternion_to_matrix
from ..registry import DATASETS
from .common import (
    collate_scene_samples,
    load_image,
    resize_intrinsics,
    T_cam__flipped_cam,
    voxel_coordinates,
)
from .spec import DatasetSpec



CLASS_NAMES = (
    "empty",
    "barrier",
    "bicycle",
    "bus",
    "car",
    "construction_vehicle",
    "motorcycle",
    "pedestrian",
    "traffic_cone",
    "trailer",
    "truck",
    "driveable_surface",
    "other_flat",
    "sidewalk",
    "terrain",
    "manmade",
    "vegetation",
    "ignored",
)


def _T_global__lidar(info):
    T_ego__lidar = torch.eye(4, dtype=torch.float64)
    T_ego__lidar[:3, :3] = quaternion_to_matrix(
        torch.as_tensor(info["lidar2ego_rotation"], dtype=torch.float64)
    )
    T_ego__lidar[:3, 3] = torch.as_tensor(
        info["lidar2ego_translation"], dtype=torch.float64,
    )

    T_global__ego = torch.eye(4, dtype=torch.float64)
    T_global__ego[:3, :3] = quaternion_to_matrix(
        torch.as_tensor(info["ego2global_rotation"], dtype=torch.float64)
    )
    T_global__ego[:3, 3] = torch.as_tensor(
        info["ego2global_translation"], dtype=torch.float64,
    )

    return T_global__ego @ T_ego__lidar


@DATASETS.register(name="NuScenes")
class NuScenes(Dataset):
    spec = DatasetSpec(CLASS_NAMES, ignore_idx=17)
    voxel_size = 0.5
    voxel_origin = torch.tensor((-50.0, -50.0, -5.0))
    grid_size = (200, 200, 16)

    def __init__(self, root, split="train", image_size=(420, 742),
                 random_offset=False, color_jitter=None,
                 horizontal_flip_probability=0.0):
        self.root = Path(root)
        self.split = split
        self.image_size = tuple(image_size)

        metadata_path = (
            self.root / "quadricformer"
            / f"nuscenes_temporal_infos_{split}.pkl"
        )

        with metadata_path.open("rb") as stream:
            scene_infos = pickle.load(stream)["infos"]

        self.samples = [
            (scene_name, sample_index, info)
            for scene_name, infos in scene_infos.items()
            for sample_index, info in enumerate(infos)
        ]
        training = split == "train"
        self.random_offset = bool(random_offset and training)
        self.color_jitter = color_jitter if training else None
        self.horizontal_flip_probability = (
            float(horizontal_flip_probability) if training else 0.0
        )

    def __len__(self):

        return len(self.samples)

    def _camera_data(self, info, flip_horizontal):
        images = []
        intrinsics = []
        T_cam__lidar = []
        image_paths = []

        for camera in info["cams"].values():
            relative_path = Path(*Path(camera["data_path"]).parts[-3:])
            image_path = self.root / relative_path
            image, source_size = load_image(
                image_path,
                self.image_size,
                self.color_jitter,
                flip_horizontal=flip_horizontal,
            )
            images.append(image)
            intrinsics.append(resize_intrinsics(
                camera["cam_intrinsic"],
                source_size,
                self.image_size,
                flip_horizontal=flip_horizontal,
            ))

            # The training loader stores LiDAR-to-camera extrinsics in float32.
            rotation = np.linalg.inv(camera["sensor2lidar_rotation"])
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = -np.asarray(camera["sensor2lidar_translation"]) @ rotation.T
            T_cam__lidar.append(torch.from_numpy(transform).float())
            image_paths.append(str(image_path))

        T_scene__cam = torch.linalg.inv(torch.stack(T_cam__lidar))
        if flip_horizontal:
            T_scene__cam[:, 0, :].neg_()
            T_scene__cam[:, :, 0].neg_()
            # Match the float32 round trip through the augmented extrinsics.
            T_scene__cam = torch.linalg.inv(torch.linalg.inv(T_scene__cam).contiguous())

        return (
            torch.stack(images),
            torch.stack(intrinsics),
            T_scene__cam,
            image_paths,
        )

    def __getitem__(self, index):
        stream_start = False
        forced_flip = None
        predecessor = {}

        if isinstance(index, tuple):
            if len(index) == 4:
                index, stream_start, forced_flip, previous_index = index
                predecessor["previous_sample_index"] = previous_index
            else:
                index, stream_start, forced_flip = index

        scene_name, sample_index, info = self.samples[index]
        lidar_name = Path(info["lidar_path"]).name
        label_path = (
            self.root / "surroundocc" / self.split
            / "nuscenes_occ" / "samples" / f"{lidar_name}.npy"
        )
        sparse_labels = torch.from_numpy(np.load(label_path).astype(np.int64, copy=True))
        indices = sparse_labels[:, :3]
        values = sparse_labels[:, 3]
        values[values == 0] = self.spec.ignore_idx
        values[values > self.spec.ignore_idx] = self.spec.ignore_idx
        dense_voxgrid = torch.zeros(self.grid_size, dtype=torch.long)
        dense_voxgrid[indices[:, 0], indices[:, 1], indices[:, 2]] = values

        # Share one position per voxel across semantic and density queries.
        semantic_labels = dense_voxgrid.flatten()
        semantic_coordinates = voxel_coordinates(
            torch.ones_like(dense_voxgrid, dtype=torch.bool).nonzero(),
            self.voxel_origin, self.voxel_size, random_offset=self.random_offset,
        )

        flip_horizontal = (
            torch.rand(()).item() < self.horizontal_flip_probability
            if forced_flip is None else forced_flip
        )
        images, intrinsics, T_scene__cam, image_paths = self._camera_data(
            info, flip_horizontal,
        )
        T_global__scene = _T_global__lidar(info)

        if flip_horizontal:
            T_lidar__flipped_lidar = T_cam__flipped_cam.to(T_global__scene)
            T_global__scene = T_global__scene @ T_lidar__flipped_lidar

            semantic_coordinates[:, 0].neg_()

        density_coordinates = semantic_coordinates[semantic_labels > 0]

        return {
            "images": images,
            "intrinsics": intrinsics,
            "T_scene__cam": T_scene__cam,
            "T_global__scene": T_global__scene,
            "semantic_coordinates": semantic_coordinates,
            "semantic_labels": semantic_labels,
            "density_coordinates": density_coordinates,
            "sample_id": info["token"],
            "metadata": {
                **predecessor,
                "image_paths": image_paths,
                "voxel_path": str(label_path),
                "scene_name": scene_name,
                "sample_index": sample_index,
                "stream_start": stream_start,
                "flip_horizontal": flip_horizontal,
            },
        }

    collate_fn = staticmethod(collate_scene_samples)
