"""Geometry in float32, independently compilable from the image network."""
import torch
from torch.nn import functional as F



def compute_rays(image_size, intrinsics, T_scene__cam, patch_size=14, include_origin=True):
    """Return [B,V*Hp*Wp,3 or 6], directions followed by optional origins.

    image_size is the Python tuple (height, width); intrinsics [B,V,3,3]
    are in pixels; T_scene__cam [B,V,4,4] maps camera to scene coordinates.
    Coordinate transforms use column vectors and left multiplication:
    direction_scene = R_scene__cam @ direction_cam.
    All images in one batch have the same size. This function deliberately
    remains separate from GNFormer.forward for torch.compile.
    """
    height, width = image_size

    if height <= 0 or width <= 0 or height % patch_size or width % patch_size:
        raise ValueError("Image height and width must be positive multiples of patch_size")

    if intrinsics.ndim != 4 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError("intrinsics must have shape [B,V,3,3]")

    if T_scene__cam.shape != (*intrinsics.shape[:2], 4, 4):
        raise ValueError("T_scene__cam must have shape [B,V,4,4]")

    with torch.autocast(device_type=intrinsics.device.type, enabled=False):
        K_img = intrinsics.float()
        T_scene__cam = T_scene__cam.float()
        y = torch.arange(height // patch_size, device=K_img.device, dtype=torch.float32) * patch_size + patch_size / 2
        x = torch.arange(width // patch_size, device=K_img.device, dtype=torch.float32) * patch_size + patch_size / 2
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        pixels_img = torch.stack((xx, yy, torch.ones_like(xx)), -1).reshape(-1, 3)
        directions_cam = F.normalize(
            torch.einsum("bvij,pj->bvpi", torch.linalg.inv(K_img), pixels_img),
            dim=-1,
        )
        directions_scene = torch.einsum(
            "bvij,bvpj->bvpi",
            T_scene__cam[..., :3, :3],
            directions_cam,
        )

        if include_origin:
            origins_scene = T_scene__cam[..., None, :3, 3].expand_as(directions_scene)
            directions_scene = torch.cat((directions_scene, origins_scene), dim=-1)

        return directions_scene.flatten(1, 2)


def normalize_intrinsics(intrinsics, image_size):
    height, width = image_size
    normalized = intrinsics.float().clone()
    normalized[..., 0, 0] /= width
    normalized[..., 1, 1] /= height
    normalized[..., 0, 2] = normalized[..., 0, 2] / width - 0.5
    normalized[..., 1, 2] = normalized[..., 1, 2] / height - 0.5

    return normalized


def quaternion_to_matrix(quaternion):
    w, x, y, z = F.normalize(quaternion, dim=-1).unbind(-1)

    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y),
    ), dim=-1).unflatten(-1, (3, 3))


def matrix_to_quaternion(matrix):
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = matrix.flatten(-2).unbind(-1)
    components_sq = torch.stack((
        1 + m00 + m11 + m22,
        1 + m00 - m11 - m22,
        1 - m00 + m11 - m22,
        1 - m00 - m11 + m22,
    ), dim=-1)
    w2, x2, y2, z2 = components_sq.unbind(-1)
    wx, wy, wz = m21 - m12, m02 - m20, m10 - m01
    xy, xz, yz = m01 + m10, m02 + m20, m12 + m21
    candidates = torch.stack((
        torch.stack((w2, wx, wy, wz), dim=-1),
        torch.stack((wx, x2, xy, xz), dim=-1),
        torch.stack((wy, xy, y2, yz), dim=-1),
        torch.stack((wz, xz, yz, z2), dim=-1),
    ), dim=-2)
    # Select the candidate scaled by the largest quaternion component.
    index = components_sq.argmax(dim=-1, keepdim=True).unsqueeze(-1)
    quaternion = candidates.gather(-2, index.expand(*index.shape[:-1], 4)).squeeze(-2)

    return F.normalize(quaternion, dim=-1)
