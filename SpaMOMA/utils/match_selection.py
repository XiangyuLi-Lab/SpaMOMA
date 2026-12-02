"""Deterministic selection and diagnostics for unmodified dense correspondences.

No transform is fitted here. Source/target grid bins are coverage bookkeeping,
not orientation, scale, handedness, or affine constraints. Confidence thresholds
always refer to the model's original probability, never sampling weights.
"""

import heapq
import math
import numpy as np


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        try:
            value = value.numpy()
        except TypeError:
            value = value.float().numpy()
    return np.asarray(value)


def validate_selection_config(conf):
    try:
        threshold = float(conf.get("match_threshold", 0.0))
    except (TypeError, ValueError) as error:
        raise ValueError("match_threshold must be in [0,1]") from error
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("match_threshold must be in [0,1]")
    mode = conf.get("selection_mode", "spatial_balanced")
    if mode != "spatial_balanced":
        raise ValueError("selection_mode must be 'spatial_balanced'")
    confidence_mode = conf.get("confidence_mode", "raw")
    if confidence_mode != "raw":
        raise ValueError("Confidence must be the raw model probability")
    result = {
        "match_threshold": threshold,
        "selection_mode": mode,
        "confidence_mode": confidence_mode,
    }
    for name, default, maximum in [
        ("spatial_grid_size", 16, 64),
        ("spatial_pool_factor", 16, 1024),
        ("max_keypoints", 4096, 1000000),
    ]:
        value = conf.get(name, default)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or not 1 <= value <= maximum
        ):
            raise ValueError(f"{name} must be an integer in [1,{maximum}]")
        result[name] = int(value)
    return result


def _arrays(warp, certainty):
    coordinates = as_numpy(warp).reshape(-1, 4)
    probability = as_numpy(certainty).reshape(-1)
    if len(coordinates) != len(probability):
        raise ValueError("Dense warp/certainty sizes differ")
    return coordinates, probability


def _cells(coordinates, grid):
    xy = np.clip(np.floor((coordinates + 1) * (grid / 2)), 0, grid - 1).astype(np.int64)
    return xy[:, 1] * grid + xy[:, 0]


def _quantiles(values):
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return dict(
        zip(
            ("min", "p05", "p25", "median", "p75", "p95", "max"),
            map(float, np.quantile(values, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])),
        )
    )


def selection_diagnostics(warp, certainty, indices, grid_size=16):
    coordinates, probability = _arrays(warp, certainty)
    indices = np.asarray(as_numpy(indices), dtype=np.int64).reshape(-1)
    if len(indices) and (indices.min() < 0 or indices.max() >= len(coordinates)):
        raise ValueError("Selected index lies outside the original dense flattening")
    selected = coordinates[indices]
    finite_coordinates = np.isfinite(coordinates).all(1)
    finite_probability = np.isfinite(probability)
    selected_finite = np.isfinite(selected).all(1)
    valid = selected[selected_finite]
    source = _cells(valid[:, :2], grid_size)
    target = _cells(valid[:, 2:], grid_size)
    bins = grid_size**2
    source_counts = np.bincount(source, minlength=bins)
    target_counts = np.bincount(target, minlength=bins)
    return {
        "dense_shape": list(warp.shape),
        "dense_count": len(coordinates),
        "selected_count": len(indices),
        "grid_size": grid_size,
        "finite_coordinate_count": int(finite_coordinates.sum()),
        "nonfinite_probability_count": int((~finite_probability).sum()),
        "probability_outside_0_1_count": int(
            ((probability < 0) | (probability > 1)).sum()
        ),
        "positive_raw_probability_count": int(
            (finite_probability & (probability > 0)).sum()
        ),
        "dense_raw_probability": _quantiles(probability),
        "selected_raw_probability": _quantiles(probability[indices]),
        "selected_nonfinite_coordinate_count": int((~selected_finite).sum()),
        "source_occupied_cells": int((source_counts > 0).sum()),
        "target_occupied_cells": int((target_counts > 0).sum()),
        "source_coverage_fraction": float((source_counts > 0).mean()),
        "target_coverage_fraction": float((target_counts > 0).mean()),
        "source_cell_counts": source_counts.reshape(grid_size, grid_size).tolist(),
        "target_cell_counts": target_counts.reshape(grid_size, grid_size).tolist(),
        "indices_refer_to": "original warp.reshape(-1,4), including both symmetric directions",
        "confidence_semantics": "original model probability; not threshold-saturated sampling weight",
    }


def spatial_balanced_indices(
    warp,
    certainty,
    num=4096,
    threshold=0.0,
    grid_size=16,
    pool_factor=16,
    valid_mask=None,
):
    """Return original dense indices using deterministic joint-cell fair queuing.

    First keep at most pool_factor*num candidates by raw probability (ties use
    original dense index). A heap then favors low source AND target occupancy;
    within equal coverage priority, larger raw probability wins. No RNG is read
    or changed. An optional mask is applied before selection (e.g. caller-owned
    tissue/cycle checks), without changing the original index space.
    """
    options = validate_selection_config(
        {
            "selection_mode": "spatial_balanced",
            "match_threshold": threshold,
            "spatial_grid_size": grid_size,
            "spatial_pool_factor": pool_factor,
            "max_keypoints": num,
        }
    )
    coordinates, probability = _arrays(warp, certainty)
    valid = (
        np.isfinite(coordinates).all(1)
        & np.isfinite(probability)
        & (probability > threshold)
        & (probability <= 1)
    )
    valid &= (np.abs(coordinates) <= 1.000001).all(1)
    if valid_mask is not None:
        mask = as_numpy(valid_mask).reshape(-1).astype(bool)
        if len(mask) != len(valid):
            raise ValueError("selection valid_mask does not match dense flattening")
        valid &= mask
    indices = np.flatnonzero(valid)
    eligible_count = len(indices)
    if len(indices):
        order = np.lexsort((indices, -probability[indices]))
        indices = indices[order[: num * pool_factor]]
    pool_count = len(indices)
    if not pool_count:
        diagnostic = selection_diagnostics(warp, certainty, [], grid_size)
        diagnostic.update(
            selection_mode="spatial_balanced",
            threshold=float(threshold),
            eligible_count=eligible_count,
            pool_count=0,
            pool_factor=pool_factor,
            status="no_eligible_candidates",
        )
        return np.empty(0, dtype=np.int64), diagnostic
    source = _cells(coordinates[indices, :2], grid_size)
    target = _cells(coordinates[indices, 2:], grid_size)
    cell_count = grid_size**2
    joint = source * cell_count + target
    order = np.lexsort((indices, -probability[indices], joint))
    indices, source, target, joint = (
        indices[order],
        source[order],
        target[order],
        joint[order],
    )
    starts = np.r_[0, np.flatnonzero(joint[1:] != joint[:-1]) + 1]
    ends = np.r_[starts[1:], pool_count]
    occupancy_source = np.zeros(cell_count, dtype=np.int64)
    occupancy_target = np.zeros(cell_count, dtype=np.int64)
    heap = []

    def entry(group, position):
        a, b = source[position], target[position]
        counts = (occupancy_source[a], occupancy_target[b])
        return (
            int(max(counts)),
            int(sum(counts)),
            -float(probability[indices[position]]),
            int(indices[position]),
            group,
            position,
        )

    for group, start in enumerate(starts):
        heapq.heappush(heap, entry(group, int(start)))
    chosen = []
    while heap and len(chosen) < num:
        item = heapq.heappop(heap)
        group, position = item[-2:]
        fresh = entry(group, position)
        if item[:2] != fresh[:2]:
            heapq.heappush(heap, fresh)
            continue
        chosen.append(int(indices[position]))
        occupancy_source[source[position]] += 1
        occupancy_target[target[position]] += 1
        if position + 1 < ends[group]:
            heapq.heappush(heap, entry(group, position + 1))
    chosen = np.asarray(chosen, dtype=np.int64)
    diagnostic = selection_diagnostics(warp, certainty, chosen, grid_size)
    diagnostic.update(
        selection_mode="spatial_balanced",
        threshold=float(threshold),
        eligible_count=eligible_count,
        pool_count=pool_count,
        pool_factor=pool_factor,
        status="completed",
        policy="raw-probability shortlist, then min(max(source occupancy,target occupancy), occupancy sum), confidence, original-index tie break",
    )
    return chosen, diagnostic
