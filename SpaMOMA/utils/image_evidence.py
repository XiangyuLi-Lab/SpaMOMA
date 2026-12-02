"""Whole-input image evidence for unrestricted source-to-reference affines.

No learned model, labels, human anchors or external registration is consulted.
Evidence is a proxy for input-image agreement, never proof of anatomical truth.
"""

from __future__ import annotations

import math
import cv2
import numpy as np


def _rgb(value):
    value = np.asarray(value)
    if value.ndim != 3 or value.shape[2] != 3 or not np.isfinite(value).all():
        raise ValueError("Expected a finite HxWx3 RGB image")
    if value.shape[0] < 3 or value.shape[1] < 3:
        raise ValueError("Images must be at least 3x3")
    if value.dtype != np.uint8:
        value = value.astype(np.float32)
        if value.min() >= 0 and value.max() <= 1:
            value = value * 255
        value = np.clip(value, 0, 255).astype(np.uint8)
    return value


def _matrix(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (2, 3) or not np.isfinite(value).all():
        raise ValueError("Affine must be a finite 2x3 source-to-reference matrix")
    return value


def _homogeneous(value):
    return np.vstack((value, [0.0, 0.0, 1.0]))


def _project(points, matrix):
    return points @ matrix[:, :2].T + matrix[:, 2]


def _mask(rgb):
    # The same rule treats white and black canvas symmetrically, and is
    # invariant to channel permutations and global intensity inversion.
    return ((rgb.min(axis=2) < 250) & (rgb.max(axis=2) > 5)).astype(np.float32)


def _resize(image, factor):
    h, w = image.shape[:2]
    nw, nh = max(3, round(w * factor)), max(3, round(h * factor))
    sx, sy = nw / w, nh / h
    transform = np.array(
        [[sx, 0.0, (sx - 1) / 2], [0.0, sy, (sy - 1) / 2], [0.0, 0.0, 1.0]]
    )
    interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, (nw, nh), interpolation=interpolation), transform


def _tensor(rgb):
    smooth = cv2.GaussianBlur(rgb.astype(np.float32) / 255.0, (0, 0), 0.8)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    return np.stack(
        (np.sum(gx * gx, axis=2), np.sum(gx * gy, axis=2), np.sum(gy * gy, axis=2)),
        axis=2,
    )


def _transform_tensor(tensor, linear):
    inverse = np.linalg.inv(linear)
    xx, xy, yy = (tensor[..., i] for i in range(3))
    a, b, c, d = inverse[0, 0], inverse[0, 1], inverse[1, 0], inverse[1, 1]
    return np.stack(
        (
            a * a * xx + 2 * a * c * xy + c * c * yy,
            a * b * xx + (a * d + b * c) * xy + c * d * yy,
            b * b * xx + 2 * b * d * xy + d * d * yy,
        ),
        axis=2,
    )


def _contour(mask, maximum=4096):
    contours, _ = cv2.findContours(
        (mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return np.empty((0, 2))
    points = np.concatenate(contours).reshape(-1, 2).astype(np.float64)
    if len(points) > maximum:
        points = points[np.linspace(0, len(points) - 1, maximum).astype(int)]
    return points


def _nearest(query, reference):
    try:
        from scipy.spatial import cKDTree

        return cKDTree(reference).query(query, workers=1)[0]
    except ImportError:
        # Bounded-memory fallback for CPU installations without SciPy.
        result = []
        for start in range(0, len(query), 128):
            square = np.sum(
                (query[start : start + 128, None] - reference[None]) ** 2, axis=2
            )
            result.append(np.sqrt(square.min(axis=1)))
        return np.concatenate(result)


def _correlation(first, second):
    first, second = first.astype(np.float64), second.astype(np.float64)
    first -= first.mean()
    second -= second.mean()
    norm = np.linalg.norm(first) * np.linalg.norm(second)
    return float(np.clip(first @ second / norm, -1, 1)) if norm > 1e-12 else None


class AlignmentEvidence:
    """Cache masks/contours/gradient tensors for many affine candidates.

    Coordinates always use OpenCV pixel centers. Source and reference may have
    different dimensions. Both stages may reflect or have arbitrary real scale
    and shear; no determinant sign or pose range is used as a hard criterion.
    """

    def __init__(self, reference_rgb, source_rgb, max_size=512):
        if not isinstance(max_size, (int, np.integer)) or max_size < 16:
            raise ValueError("max_size must be an integer >=16")
        reference_rgb, source_rgb = _rgb(reference_rgb), _rgb(source_rgb)
        self.reference_shape, self.source_shape = reference_rgb.shape, source_rgb.shape
        self.reference_diagonal = float(math.hypot(*self.reference_shape[:2]))
        reference_mask, source_mask = _mask(reference_rgb), _mask(source_rgb)
        self.reference_area, self.source_area = float(reference_mask.sum()), float(
            source_mask.sum()
        )
        factor = min(
            1.0,
            float(max_size) / max(*self.reference_shape[:2], *self.source_shape[:2]),
        )
        self.reference, self.reference_resize = _resize(reference_rgb, factor)
        self.source, self.source_resize = _resize(source_rgb, factor)
        self.reference_mask = cv2.resize(
            reference_mask, self.reference.shape[1::-1], interpolation=cv2.INTER_AREA
        )
        self.source_mask = cv2.resize(
            source_mask, self.source.shape[1::-1], interpolation=cv2.INTER_AREA
        )
        self.reference_tensor, self.source_tensor = _tensor(self.reference), _tensor(
            self.source
        )
        kernel = np.ones((5, 5), np.uint8)
        self.reference_interior = cv2.erode(
            (self.reference_mask > 0.99).astype(np.uint8), kernel
        )
        self.source_interior = cv2.erode(
            (self.source_mask > 0.99).astype(np.uint8), kernel
        )
        self.reference_contour = _project(
            _contour(self.reference_mask), np.linalg.inv(self.reference_resize)[:2]
        )
        self.source_contour = _project(
            _contour(self.source_mask), np.linalg.inv(self.source_resize)[:2]
        )
        self.reference_pixel_area = float(
            abs(np.linalg.det(self.reference_resize[:2, :2]))
        )
        self.max_size = int(max_size)
        self.input_information = {}
        for name, tensor, mask in [
            ("reference", self.reference_tensor, self.reference_mask),
            ("source", self.source_tensor, self.source_mask),
        ]:
            energy = np.sqrt(np.maximum(tensor[..., 0] + tensor[..., 2], 0))
            signal = float(np.percentile(energy, 95))
            fraction = float(mask.mean())
            self.input_information[name] = {
                "gradient_p95": signal,
                "foreground_fraction": fraction,
                "informative": signal > 1e-6 or 0 < fraction < 0.99,
            }

    def _small_matrix(self, matrix):
        return (
            self.reference_resize
            @ _homogeneous(matrix)
            @ np.linalg.inv(self.source_resize)
        )[:2]

    def score(self, matrix):
        matrix = _matrix(matrix)
        determinant = float(np.linalg.det(matrix[:, :2]))
        stats = {
            "status": "measured",
            "score": None,
            "valid": True,
            "evaluable": True,
            "matrix": matrix.tolist(),
            "reference_shape": list(self.reference_shape),
            "source_shape": list(self.source_shape),
            "max_size": self.max_size,
            "determinant": determinant,
            "orientation_reversing": determinant < 0,
            "anatomical_accuracy_validated": False,
            "evidence_source": "input_RGB_only_no_labels_landmarks_or_external_registration",
            "input_information": self.input_information,
        }
        if self.reference_area == 0 or self.source_area == 0:
            stats.update(
                status="empty_foreground",
                valid=False,
                evaluable=False,
                reason="No usable input foreground",
            )
            return stats
        if not all(value["informative"] for value in self.input_information.values()):
            stats.update(
                status="uninformative_input",
                valid=False,
                evaluable=False,
                reason="At least one image is constant canvas without informative tissue outline or internal gradients",
            )
            return stats
        try:
            np.linalg.inv(matrix[:, :2])
        except np.linalg.LinAlgError:
            stats.update(
                status="singular_affine",
                valid=False,
                evaluable=False,
                reason="Affine has no inverse",
            )
            return stats
        small = self._small_matrix(matrix)
        dsize = self.reference.shape[1::-1]
        warped_mask = cv2.warpAffine(
            self.source_mask,
            small,
            dsize,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        visible_area = float(warped_mask.sum() / self.reference_pixel_area)
        intersection = float(
            np.minimum(self.reference_mask, warped_mask).sum()
            / self.reference_pixel_area
        )
        expected_area = abs(determinant) * self.source_area
        ref_coverage = min(1.0, intersection / self.reference_area)
        src_coverage = (
            min(1.0, intersection / expected_area) if expected_area > 0 else 0.0
        )
        symmetric = (
            2 * ref_coverage * src_coverage / (ref_coverage + src_coverage)
            if ref_coverage + src_coverage
            else 0.0
        )
        stats["coverage"] = {
            "reference_foreground_area_px": self.reference_area,
            "source_foreground_area_px": self.source_area,
            "expected_mapped_source_area_px": expected_area,
            "visible_mapped_source_area_px": visible_area,
            "intersection_area_px": intersection,
            "reference_fraction": ref_coverage,
            "source_full_domain_fraction": src_coverage,
            "symmetric": symmetric,
            "visible_source_fraction": (
                min(1.0, visible_area / expected_area) if expected_area > 0 else 0.0
            ),
            "cropped_dice_proxy": 2
            * intersection
            / (self.reference_area + visible_area),
            "note": "Source denominator includes expected mapped tissue outside the reference canvas. Genuine partial overlap may reduce this soft score.",
        }
        contour_mean = contour_p95 = contour_score = None
        if len(self.reference_contour) and len(self.source_contour):
            mapped_contour = _project(self.source_contour, matrix)
            forward = _nearest(mapped_contour, self.reference_contour)
            backward = _nearest(self.reference_contour, mapped_contour)
            contour_mean = float((forward.mean() + backward.mean()) / 2)
            contour_p95 = float(
                max(np.percentile(forward, 95), np.percentile(backward, 95))
            )
            contour_score = float(
                np.exp(-contour_mean / (0.02 * self.reference_diagonal))
            )
            stats["contour"] = {
                "symmetric_mean_px": contour_mean,
                "worst_direction_p95_px": contour_p95,
                "symmetric_mean_fraction_reference_diagonal": contour_mean
                / self.reference_diagonal,
                "source_to_reference_mean_px": float(forward.mean()),
                "reference_to_source_mean_px": float(backward.mean()),
                "score": contour_score,
                "includes_mapped_source_contour_outside_canvas": True,
            }
        else:
            stats["contour"] = {"symmetric_mean_px": None, "score": None}
        warped_tensor = cv2.warpAffine(
            self.source_tensor, small, dsize, flags=cv2.INTER_LINEAR
        )
        warped_tensor = _transform_tensor(warped_tensor, small[:, :2])
        warped_interior = cv2.warpAffine(
            self.source_interior, small, dsize, flags=cv2.INTER_NEAREST
        )
        interior = (self.reference_interior > 0) & (warped_interior > 0)
        correlation = tensor_similarity = None
        informative = 0
        if interior.sum() >= 16:
            first, second = self.reference_tensor[interior], warped_tensor[interior]
            energy_a = np.sqrt(np.maximum(first[:, 0] + first[:, 2], 0))
            energy_b = np.sqrt(np.maximum(second[:, 0] + second[:, 2], 0))
            correlation = _correlation(energy_a, energy_b)
            # Symmetric off-diagonal tensor terms count twice in Frobenius norm.
            product = (
                first[:, 0] * second[:, 0]
                + 2 * first[:, 1] * second[:, 1]
                + first[:, 2] * second[:, 2]
            )
            norm = np.sqrt(
                (first[:, 0] ** 2 + 2 * first[:, 1] ** 2 + first[:, 2] ** 2)
                * (second[:, 0] ** 2 + 2 * second[:, 1] ** 2 + second[:, 2] ** 2)
            )
            valid = norm > 1e-12
            informative = int(valid.sum())
            if informative:
                tensor_similarity = float(
                    np.clip(
                        np.average(
                            product[valid] / norm[valid], weights=np.sqrt(norm[valid])
                        ),
                        0,
                        1,
                    )
                )
        stats["internal_structure"] = {
            "overlap_interior_pixels": int(interior.sum()),
            "informative_tensor_pixels": informative,
            "gradient_energy_correlation": correlation,
            "structure_tensor_similarity": tensor_similarity,
            "photometric_invariance": "channel permutation/global inversion; no learned recoloring",
            "spatial_derivative_correction": "A_inverse_transpose @ J_source @ A_inverse",
        }
        structure_values = [
            v
            for v in (
                max(0.0, correlation) if correlation is not None else None,
                tensor_similarity,
            )
            if v is not None
        ]
        structure_score = float(np.mean(structure_values)) if structure_values else None
        parts = [(contour_score, 0.55), (structure_score, 0.45)]
        parts = [(value, weight) for value, weight in parts if value is not None]
        stats["score"] = (
            float(
                symmetric
                * sum(value * weight for value, weight in parts)
                / sum(weight for _, weight in parts)
            )
            if parts
            else float(symmetric)
        )
        stats["score_definition"] = (
            "symmetric full-domain foreground coverage times soft contour/internal-structure agreement; not a probability or accuracy score"
        )
        return stats


def score_alignment(reference_rgb, source_rgb, matrix, *, max_size=512):
    return AlignmentEvidence(reference_rgb, source_rgb, max_size=max_size).score(matrix)
