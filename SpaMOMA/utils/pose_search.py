"""Lossless coarse matching views and exact affine coordinate composition.

Coordinates are (x, y) RGB pixel centers: the first center is (0, 0).
Rotations use NumPy's counterclockwise convention; a horizontal flip is
applied *after* rotation. These views propose correspondence searches only:
the affine subsequently estimated for each view remains fully unrestricted.
No image resampling, color adjustment, random operation, or model is used.
"""
from __future__ import annotations

import numpy as np


def coarse_pose_views(source_rgb):
    """Return eight ``(name, view, source_original_to_view)`` candidates.

    Order is rot000, rot000_flipx, rot090, rot090_flipx, ... . ``view`` is an
    independent, C-contiguous RGB array with unchanged dtype/channel values.
    Each 3x3 float64 matrix maps original pixel centers to that view exactly,
    including non-square image sizes and the half-pixel image boundaries.
    Use the matrix inverse to map a view correspondence back to the source.
    """
    rgb = np.asarray(source_rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError('source_rgb must be a nonempty H x W x 3 RGB array')
    height, width = rgb.shape[:2]
    rotations = (
        np.eye(3, dtype=np.float64),
        np.array([[0., 1., 0.], [-1., 0., width-1.], [0., 0., 1.]]),
        np.array([[-1., 0., width-1.], [0., -1., height-1.], [0., 0., 1.]]),
        np.array([[0., -1., height-1.], [1., 0., 0.], [0., 0., 1.]]),
    )
    candidates = []
    for quarter_turns, rotation in enumerate(rotations):
        rotated = np.rot90(rgb, quarter_turns)
        name = f'rot{quarter_turns*90:03d}'
        candidates.append((name, rotated.copy(order='C'), rotation.copy()))
        flip = np.array([[-1., 0., rotated.shape[1]-1.], [0., 1., 0.], [0., 0., 1.]])
        candidates.append((name+'_flipx', np.fliplr(rotated).copy(order='C'), flip @ rotation))
    return candidates


def _homogeneous_affine(matrix, name):
    array = np.asarray(matrix, dtype=np.float64)
    if array.shape == (2, 3):
        array = np.vstack((array, [0., 0., 1.]))
    elif array.shape != (3, 3):
        raise ValueError(f'{name} must have shape (2, 3) or (3, 3)')
    if not np.isfinite(array).all() or not np.allclose(array[2], [0., 0., 1.], rtol=0., atol=1e-12):
        raise ValueError(f'{name} must be a finite affine matrix with last row [0, 0, 1]')
    return array


def compose_view_affine(view_to_ref, source_original_to_view):
    """Compose ``view_to_ref @ source_original_to_view`` in pixel coordinates.

    The returned original-source-to-reference matrix has the same shape as
    ``view_to_ref`` (2x3 or 3x3). Arbitrary shear, anisotropic scale, rotation,
    translation, and reflection are preserved, without determinant bounds.
    ``source_original_to_view`` is normally the 3x3 matrix from the candidate.
    """
    shape = np.asarray(view_to_ref).shape
    affine = _homogeneous_affine(view_to_ref, 'view_to_ref')
    pose = _homogeneous_affine(source_original_to_view, 'source_original_to_view')
    composed = affine @ pose
    return composed[:2].copy() if shape == (2, 3) else composed


def foreground_moment_affines(reference_mask, source_mask):
    """Propose 16 full affines from whole-foreground moments, without fitting.

    These initializers align foreground means and covariance matrices. They
    do not establish anatomical correspondence and must not be treated as
    accepted alignments. Every fixed 45-degree rotation and both handednesses
    remain available. Coordinates are original integer pixel centers.
    """
    def moments(mask):
        mask = np.asarray(mask)
        if mask.ndim != 2 or not np.isfinite(mask).all():
            raise ValueError('Foreground mask must be a finite 2D array')
        y, x = np.nonzero(mask > .5)
        if len(x) < 3:
            raise ValueError('Insufficient foreground for 2D moments')
        points = np.column_stack((x, y)).astype(np.float64)
        mean = points.mean(axis=0)
        centered = points - mean
        covariance = centered.T @ centered / len(points)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if eigenvalues[0] <= np.finfo(float).eps * max(1., eigenvalues[-1]) * 16:
            raise ValueError('Foreground covariance is numerically rank deficient')
        root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
        inverse_root = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
        return mean, root, inverse_root

    reference_mean, reference_root, _ = moments(reference_mask)
    source_mean, _, source_inverse = moments(source_mask)
    proposals = []
    for angle in range(0, 360, 45):
        radians = np.deg2rad(angle)
        rotation = np.array([[np.cos(radians), -np.sin(radians)],
                             [np.sin(radians), np.cos(radians)]])
        for reflection in (False, True):
            orthogonal = rotation @ np.diag([-1., 1.]) if reflection else rotation
            linear = reference_root @ orthogonal @ source_inverse
            affine = np.eye(3)
            affine[:2] = np.column_stack((linear, reference_mean - linear @ source_mean))
            proposals.append((f'moment{angle:03d}' + ('_flipx' if reflection else ''), affine))
    return proposals
