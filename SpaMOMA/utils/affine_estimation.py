"""Deterministic, spatially balanced estimation of a full six-parameter affine.

Only NumPy is imported. Reflections, anisotropic scaling and shear are retained.
Reliability diagnostics describe correspondence evidence, not registration
accuracy; callers must not interpret an estimated matrix as validated anatomy.
"""
from __future__ import annotations

import numpy as np


def _normalization(points, shape):
    if shape is not None:
        dims = np.asarray(shape[:2], dtype=float)
        if dims.shape != (2,) or not np.isfinite(dims).all() or (dims <= 0).any():
            raise ValueError("Image shape must be (height, width[, channels]) with positive dimensions")
        center = (dims[::-1] - 1.) / 2.
        scale = float(dims.max())
        bounds = np.array([[0., 0.], dims[::-1]])
    else:
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) / 2.
        scale = float((high - low).max())
        bounds = np.array([low, high])
    scale = max(scale, np.finfo(float).eps)
    matrix = np.array([[1. / scale, 0., -center[0] / scale],
                       [0., 1. / scale, -center[1] / scale], [0., 0., 1.]])
    return (points - center) / scale, matrix, scale, bounds


def _cells(points, bounds, grid_size):
    span = np.maximum(bounds[1] - bounds[0], np.finfo(float).eps)
    ij = np.floor((points - bounds[0]) / span * grid_size).astype(np.int64)
    ij = np.clip(ij, 0, grid_size - 1)
    return ij[:, 1] * grid_size + ij[:, 0]


def _weights(confidence, source_cells, target_cells):
    # Absolute confidence is retained, but never lets a dense local cluster
    # dominate merely by containing many more points than the rest of tissue.
    quality = .05 + .95 * np.sqrt(np.clip(confidence, 0., 1.))
    src_mass = np.bincount(source_cells, weights=quality)
    dst_mass = np.bincount(target_cells, weights=quality)
    balanced = quality / np.sqrt(src_mass[source_cells] * dst_mass[target_cells])
    return balanced / balanced.sum(), quality


def _least_squares(source, target, weights):
    positive = weights > 0
    if positive.sum() < 3:
        return None
    design = np.column_stack((source[positive], np.ones(positive.sum())))
    root = np.sqrt(weights[positive])
    coefficients, _, rank, _ = np.linalg.lstsq(design * root[:, None], target[positive] * root[:, None], rcond=None)
    if rank < 3 or not np.isfinite(coefficients).all():
        return None
    matrix = coefficients.T
    singular = np.linalg.svd(matrix[:, :2], compute_uv=False)
    # Only floating-point singularity, never an anatomical scale/det bound.
    if singular[0] == 0 or singular[-1] <= singular[0] * np.finfo(float).eps * 8:
        return None
    return matrix


def _errors(matrix, source, target):
    forward_vector = source @ matrix[:, :2].T + matrix[:, 2] - target
    backward_vector = (target - matrix[:, 2]) @ np.linalg.inv(matrix[:, :2]).T - source
    forward = np.linalg.norm(forward_vector, axis=1)
    backward = np.linalg.norm(backward_vector, axis=1)
    return np.sqrt(.5 * (forward ** 2 + backward ** 2)), forward, backward


def _score(matrix, source, target, weights, source_cells, target_cells, threshold):
    error, _, _ = _errors(matrix, source, target)
    inside = error <= threshold
    kernel = np.maximum(0., 1. - (error / threshold) ** 2)
    mass = float(weights @ kernel)
    coverage = min(len(np.unique(source_cells[inside])) / len(np.unique(source_cells)),
                   len(np.unique(target_cells[inside])) / len(np.unique(target_cells))) if inside.any() else 0.
    # A local perfect fit cannot win solely through multiplicity. Coverage is
    # a soft score, not a hard ban on genuine partial overlaps.
    return mass * (.5 + .5 * coverage), error, inside


def _refine(matrix, source, target, weights, source_cells, target_cells, threshold, iterations):
    best = matrix
    best_score, _, _ = _score(matrix, source, target, weights, source_cells, target_cells, threshold)
    for _ in range(iterations):
        error, _, _ = _errors(matrix, source, target)
        ratio = error / (2. * threshold)
        robust = np.maximum(0., 1. - ratio ** 2) ** 2
        updated = _least_squares(source, target, weights * robust)
        if updated is None:
            break
        score, _, _ = _score(updated, source, target, weights, source_cells, target_cells, threshold)
        if score > best_score:
            best, best_score = updated, score
        change = np.max(np.abs(updated - matrix))
        matrix = updated
        if change < 1e-10:
            break
    return best, best_score


def _hull_area(points):
    """Monotone-chain area, including the zero-area collinear case."""
    if len(points) < 3:
        return 0.
    points = np.unique(points, axis=0)
    points = points[np.lexsort((points[:, 1], points[:, 0]))]
    def cross(a, b, c):
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    halves = []
    for sequence in (points, points[::-1]):
        half = []
        for point in sequence:
            while len(half) >= 2 and cross(half[-2], half[-1], point) <= 0:
                half.pop()
            half.append(point)
        halves.append(half[:-1])
    hull = np.asarray(halves[0] + halves[1])
    if len(hull) < 3:
        return 0.
    return float(.5 * abs(np.dot(hull[:, 0], np.roll(hull[:, 1], 1)) - np.dot(hull[:, 1], np.roll(hull[:, 0], 1))))


def _support(points, cells, inside, bounds):
    selected = points[inside]
    eigen = np.linalg.eigvalsh(np.cov(selected.T)) if len(selected) >= 3 else np.zeros(2)
    eigen = np.maximum(eigen, 0.)
    extent_area = float(np.prod(bounds[1] - bounds[0]))
    return {"occupied_cells": int(len(np.unique(cells))),
            "inlier_cells": int(len(np.unique(cells[inside]))),
            "cell_coverage": float(len(np.unique(cells[inside])) / len(np.unique(cells))),
            "convex_hull_area": _hull_area(selected),
            "convex_hull_fraction_of_domain": _hull_area(selected) / extent_area if extent_area > 0 else 0.,
            "covariance_eigenvalues": eigen.tolist(),
            "spread_ratio": float(eigen[0] / eigen[-1]) if eigen[-1] > 0 else 0.}


def fit_affine(source_points, target_points, confidence=None, *, mask=None,
               source_shape=None, target_shape=None, seed=42, options=None,
               candidate_scorer=None):
    """Fit ``target = source @ matrix[:,:2].T + matrix[:,2]``.

    ``source_shape``/``target_shape`` are (H,W[,C]); supplying them makes the
    isotropic normalization independent of observed match coverage. Otherwise
    each correspondence bounding box defines its domain. Confidence should be
    the original probability in [0,1], before sampling-weight saturation.

    Options: threshold=.01 (RMS symmetric transfer distance in independently
    isotropically normalized domains), max_candidates=1024, grid_size=6,
    irls_iterations=8, refine_candidates=12, max_points=8192. No restriction is
    placed on affine determinant sign, physical magnification or shear.

    Returns (2x3 ndarray, JSON-serializable diagnostics). Algebraically
    unidentifiable or insufficient input returns (None, diagnostics). A matrix
    is *estimated*, not proven reliable or anatomically correct. The original
    input mask order is retained in diagnostics['inlier_mask'].
    Optional candidate_scorer(original_pixel_matrix, point_diagnostics) ranks
    distinct consensuses using evidence from the input images. It returns a
    finite scalar. With None, the archived point-only algorithm is unchanged.
    """
    source = np.asarray(source_points, dtype=float)
    target = np.asarray(target_points, dtype=float)
    if source.ndim != 2 or source.shape[1:] != (2,) or target.shape != source.shape:
        raise ValueError("source_points and target_points must have identical Nx2 shapes")
    count = len(source)
    confidence = np.ones(count) if confidence is None else np.asarray(confidence, dtype=float)
    if confidence.shape != (count,):
        raise ValueError("confidence must have shape (N,)")
    active = np.ones(count, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).copy()
    if active.shape != (count,):
        raise ValueError("mask must have shape (N,)")
    config = {"threshold": .01, "max_candidates": 1024, "grid_size": 6,
              "irls_iterations": 8, "refine_candidates": 12, "max_points": 8192}
    unknown = set(options or {}) - set(config)
    if unknown:
        raise ValueError(f"Unknown affine estimation options: {sorted(unknown)}")
    config.update(options or {})
    threshold = float(config["threshold"])
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    for key in ("max_candidates", "grid_size", "irls_iterations", "refine_candidates", "max_points"):
        if not isinstance(config[key], (int, np.integer)) or config[key] < (0 if key == "irls_iterations" else 1):
            raise ValueError(f"{key} must be a valid nonnegative/positive integer")
        config[key] = int(config[key])
    config['threshold'] = threshold
    if config['max_points'] < 3:
        raise ValueError('max_points must be at least 3')
    active &= np.isfinite(source).all(axis=1) & np.isfinite(target).all(axis=1) & np.isfinite(confidence)
    diagnostics = {"status": "unidentifiable", "n_input": count, "n_valid": int(active.sum()),
                   "n_excluded": int((~active).sum()), "seed": int(seed), "options": config,
                   "model": "full_affine_6dof", "registration_accuracy_validated": False,
                   "inlier_mask": [False] * count, "warnings": []}
    if active.sum() < 3:
        diagnostics['reason'] = 'fewer_than_three_finite_unmasked_correspondences'
        return None, diagnostics
    indices = np.flatnonzero(active)
    order = np.lexsort((confidence[indices], target[indices, 1], target[indices, 0], source[indices, 1], source[indices, 0]))
    indices = indices[order]
    source, target, confidence = source[indices], target[indices], confidence[indices]
    if (confidence < 0).any() or (confidence > 1).any():
        diagnostics['warnings'].append('raw_confidence_outside_probability_range_clipped')
    if not (confidence > 0).any():
        diagnostics['warnings'].append('no_positive_confidence_geometry_only_estimate')
    src, ns, src_scale, src_bounds = _normalization(source, source_shape)
    dst, nt, dst_scale, dst_bounds = _normalization(target, target_shape)
    src_cells = _cells(source, src_bounds, config['grid_size'])
    dst_cells = _cells(target, dst_bounds, config['grid_size'])
    weights, quality = _weights(confidence, src_cells, dst_cells)
    if np.linalg.matrix_rank(np.column_stack((src, np.ones(len(src))))) < 3:
        diagnostics['reason'] = 'source_points_are_collinear_or_coincident'
        return None, diagnostics
    if np.linalg.matrix_rank(np.column_stack((dst, np.ones(len(dst))))) < 3:
        diagnostics['reason'] = 'target_points_are_collinear_or_coincident'
        return None, diagnostics
    # Round-robin highest confidence from each source/target cell prevents an
    # optional computational cap from becoming a global top-confidence crop.
    fit_indices = np.arange(len(src))
    if len(src) > config['max_points']:
        queues = []
        for cells in (src_cells, dst_cells):
            for cell in np.unique(cells):
                members = np.flatnonzero(cells == cell)
                queues.append(members[np.argsort(-quality[members], kind='stable')])
        chosen, seen, depth = [], set(), 0
        while len(chosen) < config['max_points']:
            for queue in queues:
                if depth < len(queue) and int(queue[depth]) not in seen:
                    seen.add(int(queue[depth])); chosen.append(int(queue[depth]))
                    if len(chosen) == config['max_points']:
                        break
            depth += 1
        fit_indices = np.asarray(sorted(chosen))
    x, y = src[fit_indices], dst[fit_indices]
    sx, sy = src_cells[fit_indices], dst_cells[fit_indices]
    weight, point_quality = _weights(confidence[fit_indices], sx, sy)
    groups = [[np.flatnonzero(cells == cell) for cell in np.unique(cells)] for cells in (sx, sy)]
    rng = np.random.default_rng(int(seed))
    candidates, tried = [], 0
    def consider(matrix):
        if matrix is not None:
            score, _, inside = _score(matrix, x, y, weight, sx, sy, threshold)
            if inside.sum() >= 3:
                candidates.append((score, matrix))
    consider(_least_squares(x, y, weight))
    for trial in range(config['max_candidates']):
        group = groups[trial % 2]
        if len(group) >= 3:
            selected_groups = rng.choice(len(group), 3, replace=False)
            selected = []
            for g in selected_groups:
                pool = group[g]
                # Alternate confidence-guided and uniform proposals so an
                # uncalibrated confident false match cannot monopolize trials.
                probability = point_quality[pool] / point_quality[pool].sum() if trial % 4 < 2 else None
                selected.append(rng.choice(pool, p=probability))
            selected = np.asarray(selected)
        else:
            selected = rng.choice(len(x), 3, replace=False)
        tried += 1
        consider(_least_squares(x[selected], y[selected], np.ones(3)))
    if not candidates:
        diagnostics['reason'] = 'no_invertible_full_affine_consensus'
        diagnostics['candidate_trials'] = tried
        return None, diagnostics
    candidates.sort(key=lambda item: item[0], reverse=True)
    probes = np.array([[a, b] for a in np.linspace(x[:, 0].min(), x[:, 0].max(), 3)
                       for b in np.linspace(x[:, 1].min(), x[:, 1].max(), 3)])
    diverse = []
    diversity_distance = threshold * (5. if candidate_scorer is not None else .5)
    for score, proposal in candidates:
        if any(np.linalg.norm(probes @ (proposal[:, :2] - previous[:, :2]).T +
                              proposal[:, 2] - previous[:, 2], axis=1).mean() < diversity_distance
               for _, previous in diverse):
            continue
        diverse.append((score, proposal))
        if len(diverse) >= config['refine_candidates']:
            break
    finalists = []
    for _, matrix in diverse:
        refined, _ = _refine(matrix, x, y, weight, sx, sy, threshold, config['irls_iterations'])
        # Rank finalists on every valid input, not only the capped fit pool.
        score, _, _ = _score(refined, src, dst, weights, src_cells, dst_cells, threshold)
        finalists.append((score, refined))
    finalists.sort(key=lambda item: item[0], reverse=True)
    if candidate_scorer is None:
        best_score, matrix = finalists[0]
        # Refit on all observations with bounded robust influence.
        matrix, best_score = _refine(matrix, src, dst, weights, src_cells, dst_cells, threshold, config['irls_iterations'])
    else:
        image_ranked = []
        for point_score, proposal in finalists:
            proposal, point_score = _refine(proposal, src, dst, weights, src_cells, dst_cells,
                                            threshold, config['irls_iterations'])
            homogeneous = np.eye(3); homogeneous[:2] = proposal
            original_proposal = (np.linalg.inv(nt) @ homogeneous @ ns)[:2]
            _, _, proposal_inliers = _score(proposal, src, dst, weights, src_cells, dst_cells, threshold)
            external_score = float(candidate_scorer(original_proposal,
                                   {'balanced_consensus_score': float(point_score),
                                    'n_inliers': int(proposal_inliers.sum()),
                                    'source_support': _support(source, src_cells, proposal_inliers, src_bounds),
                                    'target_support': _support(target, dst_cells, proposal_inliers, dst_bounds)}))
            if np.isfinite(external_score):
                image_ranked.append((external_score, point_score, proposal))
        if not image_ranked:
            diagnostics['reason'] = 'no_finite_external_candidate_score'
            return None, diagnostics
        image_ranked.sort(key=lambda item: item[0], reverse=True)
        image_score, best_score, matrix = image_ranked[0]
        diagnostics.update(candidate_selection='input_image_and_correspondence_evidence',
                           external_candidate_score=float(image_score),
                           diverse_candidate_count=len(diverse))
    _, residual, inside = _score(matrix, src, dst, weights, src_cells, dst_cells, threshold)
    if inside.sum() < 3:
        diagnostics['reason'] = 'refinement_lost_minimal_consensus'
        return None, diagnostics
    full = np.eye(3); full[:2] = matrix
    original = (np.linalg.inv(nt) @ full @ ns)[:2]
    _, forward, backward = _errors(matrix, src, dst)
    original_inliers = np.zeros(count, dtype=bool); original_inliers[indices] = inside
    domain = np.array([[a, b] for a in np.linspace(src[:, 0].min(), src[:, 0].max(), 5)
                       for b in np.linspace(src[:, 1].min(), src[:, 1].max(), 5)])
    alternatives = []
    for score, other in finalists:
        difference = float(np.linalg.norm(domain @ (matrix[:, :2] - other[:, :2]).T + matrix[:, 2] - other[:, 2], axis=1).mean())
        if difference > threshold:
            alternatives.append({'score': float(score), 'mean_normalized_target_displacement': difference,
                                 'score_gap': float(best_score - score)})
    singular = np.linalg.svd(original[:, :2], compute_uv=False)
    ambiguous = any(a['score'] >= best_score * .9 for a in alternatives)
    if ambiguous:
        diagnostics['warnings'].append('competing_spatially_distinct_consensus')
    diagnostics.update(status='estimated', reason=None, matrix=original.tolist(),
                       n_fit_points=len(x), n_inliers=int(inside.sum()), inliers=int(inside.sum()), inlier_ratio=float(inside.mean()),
                       inlier_mask=original_inliers.tolist(), balanced_consensus_score=float(best_score),
                       candidate_trials=tried, candidate_valid=len(candidates), ambiguous=ambiguous,
                       competing_candidates=alternatives[:5],
                       determinant=float(np.linalg.det(original[:, :2])), singular_values=singular.tolist(),
                       orientation_reversing=bool(np.linalg.det(original[:, :2]) < 0),
                       normalization={'source_scale': src_scale, 'target_scale': dst_scale,
                                      'source_matrix': ns.tolist(), 'target_matrix': nt.tolist()},
                       median_forward_residual_px=float(np.median(forward[inside]) * dst_scale),
                       median_backward_residual_px=float(np.median(backward[inside]) * src_scale),
                       median_symmetric_residual_normalized=float(np.median(residual[inside])),
                       source_support=_support(source, src_cells, inside, src_bounds),
                       target_support=_support(target, dst_cells, inside, dst_bounds))
    return original, diagnostics


estimate_affine = fit_affine
