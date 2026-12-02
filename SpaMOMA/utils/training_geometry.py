"""Shared pixel-center geometry and class targets for adaptation losses."""

import math

import torch
import torch.nn.functional as F


def pixel_to_normalized(coordinates, height, width):
    """Convert zero-based pixel centres to grid_sample's centre convention."""
    size = coordinates.new_tensor((width, height))
    return 2 * (coordinates + 0.5) / size - 1


def nearest_grid_indices(coordinates, classes):
    """Nearest row-major class on an equally spaced normalized square grid.

    A boundary belongs to the lower class, matching argmin's first-index tie
    rule. Bucketizing explicit boundaries also avoids rounding a value just
    below a boundary up to it during arithmetic coordinate quantization.
    Storage is O(BHW), instead of O(B * classes * H * W).
    """
    resolution = math.isqrt(classes)
    if resolution * resolution != classes:
        raise ValueError(f"Classification grid must be square, got {classes} classes")
    centres = torch.linspace(
        -1 + 1 / resolution,
        1 - 1 / resolution,
        steps=resolution,
        device=coordinates.device,
        dtype=coordinates.dtype,
    )
    boundaries = (centres[:-1] + centres[1:]) * 0.5
    column = torch.bucketize(coordinates[..., 0].contiguous(), boundaries, right=False)
    row = torch.bucketize(coordinates[..., 1].contiguous(), boundaries, right=False)
    return row * resolution + column


def coarse_targets(pixel_gt, valid_mask, query_size, classes):
    h, w = pixel_gt.shape[1:3]
    norm = pixel_to_normalized(pixel_gt.float(), h, w)
    mapped = F.interpolate(
        norm.permute(0, 3, 1, 2), size=query_size, mode="bilinear", align_corners=False
    ).permute(0, 2, 3, 1)
    valid = (
        F.interpolate(
            valid_mask[:, None].float(), size=query_size, mode="nearest-exact"
        ).flatten(1)
        > 0.99
    )
    return nearest_grid_indices(mapped, classes).flatten(1), valid & (
        mapped.abs() < 1
    ).all(-1).flatten(1)
