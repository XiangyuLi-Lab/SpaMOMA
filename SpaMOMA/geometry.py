"""Image-edge affine transforms and align_corners=False pixel-center targets.

A single matrix maps both the PIL image and its ground-truth correspondence.
Matrices act on edge coordinates: the center of pixel (x, y) is (x+.5, y+.5).
"""
import math
import numpy as np
from PIL import Image


def spatial_affine(size, angle=0.0, flip_h=False, flip_v=False):
    """Return a forward edge-coordinate affine and expanded (width, height)."""
    width, height = size
    theta = math.radians(float(angle) % 360.0)
    c, s = round(math.cos(theta), 15), round(math.sin(theta), 15)
    rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float64)
    center = np.array([width / 2.0, height / 2.0])
    corners = np.array([[0, 0], [width, 0], [0, height], [width, height]], dtype=np.float64)
    rotated = (corners - center) @ rotation[:2, :2].T + center
    # Same center/expanded-size convention as PIL.rotate(expand=True).
    out_width = int(math.ceil(rotated[:, 0].max()) - math.floor(rotated[:, 0].min()))
    out_height = int(math.ceil(rotated[:, 1].max()) - math.floor(rotated[:, 1].min()))
    rotation[:2, 2] = np.array([out_width / 2.0, out_height / 2.0]) - rotation[:2, :2] @ center
    flip = np.eye(3, dtype=np.float64)
    if flip_h:
        flip[0, 0], flip[0, 2] = -1.0, width
    if flip_v:
        flip[1, 1], flip[1, 2] = -1.0, height
    return rotation @ flip, (out_width, out_height)


def warp_pil(image, matrix, output_size):
    inverse = np.linalg.inv(matrix)
    return image.transform(output_size, Image.Transform.AFFINE,
                           tuple(inverse[:2].reshape(-1)),
                           resample=Image.Resampling.BILINEAR)


def correspondence_grid(source_size, target_size, resized, matrix):
    """Return HxWx2 target *pixel indices* and HxW in-bounds mask."""
    height, width = resized
    source_width, source_height = source_size
    target_width, target_height = target_size
    yy, xx = np.mgrid[:height, :width].astype(np.float64)
    source_edges = np.stack(((xx + .5) * source_width / width,
                             (yy + .5) * source_height / height,
                             np.ones_like(xx)), axis=-1)
    target_edges = source_edges @ np.asarray(matrix, dtype=np.float64).T
    target_pixels = target_edges[..., :2] * np.array([width / target_width, height / target_height]) - .5
    valid = ((target_edges[..., 0] >= -1e-7) &
             (target_edges[..., 0] <= target_width + 1e-7) &
             (target_edges[..., 1] >= -1e-7) &
             (target_edges[..., 1] <= target_height + 1e-7))
    return target_pixels.astype(np.float32), valid.astype(np.float32)
