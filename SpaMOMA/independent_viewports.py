"""Input-only independent integer viewports, all matrices in native edge coordinates.

No model, photometric operation, global RNG, or prediction-dependent selection.
The foreground policy is transported, not recomputed on either cropped image.
"""

import hashlib
import random

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import correspondence_grid

AUGMENTATION_CONFIG = {
    "version": "independent_viewports_v1",
    "crop_hw_fraction": [0.6, 1.0],
    "min_branch_original_fg_fraction": 0.25,
    "min_overlap_branch_fg_fraction": 0.25,
    "minimum_global_positive_queries": 16,
    "minimum_occupied_4x4_cells": 4,
    "global_query_grid": "DINO patch14: H//14,W//14; decoder scale label16",
    "foreground_transport": "canonical560 bilinear zeros align_cornersFalse >.999; no cropped RGB threshold",
    "geometry": "TA=translate(-Aleft,-Atop); TB=translate(-Bleft,-Btop)@R; G=TB@inv(TA)",
    "photometric": "original full R-canvas ColorJitter/channelshuffle/palette once, then B crop; A no new photo",
    "fallback": "one draw; deterministic original full A/full R-B, no redraw",
    "validation": "disabled_canonical",
    "cache": "enabled training both branches uncached including fallback",
    "visibility_scope": "point/render/crop support with query-rounding margin, not full receptive-field visibility",
}


def validate_enabled(value):
    if value is None:
        return False
    if type(value) is not bool:
        raise ValueError("independent_viewports must be a bool or None")
    return value


def supervision_sizes(resize):
    """Actual frozen architecture: DINO14 overrides CNN16; CNN8/4/2/1."""
    h, w = map(int, resize)
    if h % 14 or w % 14 or h % 8 or w % 8:
        raise ValueError("Independent viewports require model H/W divisible by14 and8")
    return [(h // 14, w // 14)] + [(h // s, w // s) for s in (8, 4, 2, 1)]


def _translation(left, top):
    m = np.eye(3, dtype=np.float64)
    m[:2, 2] = [-left, -top]
    return m


def _sample_box(size, rng):
    w, h = map(int, size)
    cw = min(w, max(1, round(w * rng.uniform(0.6, 1.0))))
    ch = min(h, max(1, round(h * rng.uniform(0.6, 1.0))))
    left, top = rng.randint(0, w - cw), rng.randint(0, h - ch)
    return (left, top, left + cw, top + ch)


def sample_boxes(size_A, size_B, sample_seed):
    digest = hashlib.sha256(
        ("independent_viewports_v1:" + str(int(sample_seed))).encode()
    ).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    return _sample_box(size_A, rng), _sample_box(size_B, rng), digest


def canonical_support(foreground, original_size):
    fg = torch.as_tensor(foreground, dtype=torch.float32).detach().cpu().contiguous()
    if fg.ndim != 2 or not bool(torch.isfinite(fg).all()):
        raise ValueError("Invalid canonical foreground")
    h, w = fg.shape
    iw, ih = original_size
    yy, xx = np.nonzero(fg.numpy() > 0.999)
    points = np.stack(
        ((xx + 0.5) * iw / w, (yy + 0.5) * ih / h, np.ones_like(xx)), axis=-1
    )
    return {
        "foreground": fg,
        "original_fg_points": points.astype(np.float64),
        "count": len(points),
    }


def _inside(points, box):
    l, t, r, b = box
    return (
        (points[:, 0] >= l + 0.5)
        & (points[:, 0] <= r - 0.5)
        & (points[:, 1] >= t + 0.5)
        & (points[:, 1] <= b - 0.5)
    )


def _global_stats(valid, resize):
    hw = supervision_sizes(resize)[0]
    selected = (
        F.interpolate(
            torch.as_tensor(valid)[None, None].float(), size=hw, mode="nearest-exact"
        )[0, 0]
        > 0.99
    )
    yy, xx = torch.where(selected)
    count = len(xx)
    cells = torch.unique((yy * 4 // hw[0]) * 4 + xx * 4 // hw[1]).numel()
    rank = (
        int(
            np.linalg.matrix_rank(
                np.stack([xx.numpy(), yy.numpy(), np.ones(count)], axis=-1)
            )
        )
        if count
        else 0
    )
    return {
        "positive_queries": count,
        "occupied_4x4_cells": cells,
        "rank": rank,
        "height": hw[0],
        "width": hw[1],
    }


def _candidate(
    original_size,
    rotated_size,
    matrix,
    resize,
    support,
    box_A,
    box_B,
    *,
    full_canvas=False,
):
    iw, ih = original_size
    h, w = resize
    al, at, ar, ab = box_A
    bl, bt, br, bb = box_B
    aw, ah, bw, bh = ar - al, ab - at, br - bl, bb - bt
    if min(aw, ah, bw, bh) <= 0:
        raise ValueError("Empty crop rectangle")
    TA, TB = _translation(al, at), _translation(bl, bt) @ matrix
    G = TB @ np.linalg.inv(TA)
    gt, bounds = correspondence_grid((aw, ah), (bw, bh), resize, G)
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    pI = np.stack(((xx + 0.5) * aw / w + al, (yy + 0.5) * ah / h + at), axis=-1)
    grid = torch.from_numpy((2 * pI / np.array([iw, ih]) - 1).astype(np.float32))[None]
    transported = F.grid_sample(
        support["foreground"][None, None],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0, 0]
    if full_canvas:
        # A rejected crop draw uses the full-canvas correspondence and foreground mask.
        transported = support["foreground"]
        physical = torch.from_numpy(bounds).bool()
    else:
        pB = (np.concatenate((pI, np.ones((h, w, 1))), axis=-1) @ TB.T)[..., :2]
        # Loss uses nearest-exact mask vs bilinear GT. Query positions differ
        # by <=.5 of the 560 lattice, not half a coarse stride. Only physical
        # canvas/crop boundaries get this margin; texture boundaries are not eroded.
        q_delta = np.array([aw / w, ah / h]) * 0.5
        b_margin = 0.5 + np.abs(G[:2, :2]) @ q_delta
        a_margin = 0.5 + q_delta
        physical_np = (
            (pI[..., 0] >= a_margin[0])
            & (pI[..., 0] <= iw - a_margin[0])
            & (pI[..., 1] >= a_margin[1])
            & (pI[..., 1] <= ih - a_margin[1])
            & (pB[..., 0] >= b_margin[0])
            & (pB[..., 0] <= bw - b_margin[0])
            & (pB[..., 1] >= b_margin[1])
            & (pB[..., 1] <= bh - b_margin[1])
        )
        physical = torch.from_numpy(physical_np)
    valid = physical & (transported > 0.999)
    points = support["original_fg_points"]
    n = max(1, support["count"])
    rotated = points @ matrix.T
    visible_A, visible_B = _inside(points, box_A), _inside(rotated, box_B)
    na, nb, common = (
        int(visible_A.sum()),
        int(visible_B.sum()),
        int((visible_A & visible_B).sum()),
    )
    stats = {
        "branch_A_fg_count": na,
        "branch_B_fg_count": nb,
        "common_fg_count": common,
        "branch_A_fraction": na / n,
        "branch_B_fraction": nb / n,
        "overlap_A_fraction": common / max(1, na),
        "overlap_B_fraction": common / max(1, nb),
        "physical_valid_fraction": float(physical.float().mean()),
        "transported_policy_fraction": float((transported > 0.999).float().mean()),
        "supervision_valid_fraction": float(valid.float().mean()),
        **_global_stats(valid, resize),
    }
    return gt, valid.float(), TA, TB, stats


def make_viewports(
    original_size, rotated_size, matrix, resize, support, sample_seed, boxes=None
):
    matrix = np.asarray(matrix, dtype=np.float64)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or abs(np.linalg.det(matrix)) < 1e-12
    ):
        raise ValueError("Invalid full affine transform")
    supervision_sizes(resize)
    a, b, digest = sample_boxes(original_size, rotated_size, sample_seed)
    if boxes is not None:
        a, b = (tuple(map(int, x)) for x in boxes)
        for box, size in ((a, original_size), (b, rotated_size)):
            if not (
                0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]
            ):
                raise ValueError("Crop outside native canvas")
    requested_A, requested_B = a, b
    gt, valid, TA, TB, requested = _candidate(
        original_size, rotated_size, matrix, resize, support, a, b
    )
    failures = []
    if min(requested["branch_A_fraction"], requested["branch_B_fraction"]) < 0.25:
        failures.append("branch_fg_below25pct")
    if min(requested["overlap_A_fraction"], requested["overlap_B_fraction"]) < 0.25:
        failures.append("overlap_below25pct")
    if requested["positive_queries"] < 16:
        failures.append("global_positive_below16")
    if requested["occupied_4x4_cells"] < 4:
        failures.append("global_spatial_cells_below4")
    if requested["rank"] < 3:
        failures.append("global_collinear")
    applied = not failures
    if failures:
        a, b = (0, 0, *original_size), (0, 0, *rotated_size)
        gt, valid, TA, TB, actual = _candidate(
            original_size, rotated_size, matrix, resize, support, a, b, full_canvas=True
        )
    else:
        actual = requested
    meta = {
        "independent_viewports": True,
        "viewport_requested": True,
        "viewport_applied": applied,
        "viewport_fallback": bool(failures),
        "viewport_fallback_reason": "|".join(failures) or "none",
        "viewport_seed_sha256": digest,
        "viewport_requested_A_box": torch.tensor(requested_A, dtype=torch.int64),
        "viewport_requested_B_box": torch.tensor(requested_B, dtype=torch.int64),
        "viewport_A_box": torch.tensor(a, dtype=torch.int64),
        "viewport_B_box": torch.tensor(b, dtype=torch.int64),
        "viewport_TA": torch.from_numpy(TA.copy()),
        "viewport_TB": torch.from_numpy(TB.copy()),
        "viewport_original_size": torch.tensor(original_size, dtype=torch.int64),
        "viewport_A_size": torch.tensor((a[2] - a[0], a[3] - a[1]), dtype=torch.int64),
        "viewport_B_size": torch.tensor((b[2] - b[0], b[3] - b[1]), dtype=torch.int64),
    }
    for prefix, stats in (("requested", requested), ("actual", actual)):
        for k, v in stats.items():
            meta["viewport_" + prefix + "_" + k] = v
    return a, b, gt, valid, meta
