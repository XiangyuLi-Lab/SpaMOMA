"""Shared two-stage, full-affine alignment with explicit matching evidence.

RGB representations and the two independently trained experts are unchanged.
Both stages may reflect, rotate, scale anisotropically and shear. Reliability
diagnostics never replace a fitted transform by an identity/coarse fallback.
"""

from pathlib import Path
import hashlib
import math
import time

import cv2
import numpy as np

from .utils.affine_estimation import fit_affine


ALIGNMENT_OPTIONS = frozenset(
    {
        "adaptive_cycle_filter",
        "affine",
        "coarse_affine",
        "coarse_cycle_rank_scale",
        "coarse_image_evidence",
        "coarse_moment_search",
        "coarse_moment_topk",
        "coarse_pose_search",
        "cycle_max_fraction",
        "cycle_weight_scale",
        "cycle_weighting",
        "dense_reselection",
        "fine_affine",
        "fine_image_evidence",
        "image_evidence",
        "image_evidence_max_size",
        "image_score_weight",
        "match_threshold",
        "max_keypoints",
        "pair_id",
        "save_dense",
        "selection_mode",
        "spatial_grid_size",
        "spatial_pool_factor",
    }
)


def normalize_alignment_config(config=None):
    """Resolve the released affine pipeline and reject unknown settings."""
    from .train import selected_recipe

    supplied = dict(config or {})
    unknown = set(supplied) - ALIGNMENT_OPTIONS
    if unknown:
        raise ValueError(f"Unknown alignment options: {sorted(unknown)}")
    options = selected_recipe()["alignment"]
    options.update(supplied)
    return options


def matching_options(config=None):
    """One matcher contract shared by the public API and its evaluator."""
    config = dict(config or {})
    defaults = {
        "selection_mode": "spatial_balanced",
        "match_threshold": 0.0,
        "max_keypoints": 4096,
        "spatial_grid_size": 16,
        "spatial_pool_factor": 16,
    }
    return {name: config.get(name, default) for name, default in defaults.items()}


class ImageExpert:
    """Production expert using the same adapter/preprocessing as evaluation."""

    def __init__(self, weights, dinov2_path, resolution=560, device=None, config=None):
        import torch
        from .utils.matcher_cache import get_cached_matcher

        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.resolution = int(resolution)
        config = dict(config or {})
        conf = {
            "dinov2_path": dinov2_path,
            "device": self.device,
            "inference_resolution": self.resolution,
            "inference_precision": "fp32",
            "strict_inference_precision": True,
            **matching_options(config),
            "seed": 42,
        }
        self.adapter = get_cached_matcher(weights, conf, True)

    def match(self, reference, source, seed, mode="off"):
        from .utils.match_dense import match_images

        self.adapter.conf["seed"] = int(seed)
        wall, cpu = time.perf_counter(), time.process_time()
        result = match_images(
            self.adapter,
            reference,
            source,
            {
                "grayscale": False,
                "force_resize": True,
                "resize_max": 1024,
                "width": self.resolution,
                "height": self.resolution,
                "dfactor": 8,
            },
            device=self.device,
        )
        return result, {
            "wall_s": time.perf_counter() - wall,
            "cpu_process_s": time.process_time() - cpu,
        }


def _numpy(value):
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def foreground_support(rgb):
    """Preserve smooth tissue; exclude white canvas and unobserved black border."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Alignment inputs must be HxWx3 RGB arrays")
    return ((rgb.min(axis=2) < 250) & (rgb.max(axis=2) > 3)).astype(np.uint8)


def sample_mask(mask, points):
    points = np.asarray(points, dtype=np.float64)
    h, w = mask.shape
    finite = np.isfinite(points).all(axis=1)
    xy = np.zeros(points.shape, dtype=np.int64)
    xy[finite] = np.rint(points[finite]).astype(np.int64)
    inside = (
        finite & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    )
    selected = np.zeros(len(points), dtype=bool)
    selected[inside] = mask[xy[inside, 1], xy[inside, 0]] > 0
    return selected


def _sample_flow(flow, points, shape):
    """Sample a normalized dense flow at original pixel-center coordinates."""
    fh, fw = flow.shape[:2]
    h, w = shape[:2]
    points = np.asarray(points)
    count = len(points)
    if not count:
        return np.empty((0, flow.shape[-1]), dtype=np.float32)
    # OpenCV remap limits each map dimension to SHRT_MAX. Dense evidence
    # contains >600k points; a bounded-width 2D map preserves their order.
    columns = min(count, 1024)
    rows = math.ceil(count / columns)
    pad = rows * columns - count
    x = ((points[:, 0] + 0.5) * fw / w - 0.5).astype(np.float32)
    y = ((points[:, 1] + 0.5) * fh / h - 0.5).astype(np.float32)
    x = np.pad(x, (0, pad), mode="edge").reshape(rows, columns)
    y = np.pad(y, (0, pad), mode="edge").reshape(rows, columns)
    return cv2.remap(
        np.asarray(flow, dtype=np.float32),
        x,
        y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(-1, flow.shape[-1])[:count]


def cycle_errors(prediction, reference_shape, source_shape):
    """Independent forward/backward flow agreement, normalized per image diagonal.

    Symmetric RoMa concatenates [grid_A, A_to_B] and [B_to_A, grid_B]
    horizontally. Its original certainty is not modified here.
    """
    whole = prediction.get("whole_matcher_output", prediction)
    dense = whole.get("corresps", prediction.get("corresps", {}))
    if "warp" not in dense:
        return None
    warp = _numpy(dense["warp"])
    if warp.ndim == 4 and warp.shape[0] == 1:
        warp = warp[0]
    if warp.ndim != 3 or warp.shape[-1] != 4 or warp.shape[1] != 2 * warp.shape[0]:
        return None  # Non-square/non-symmetric models need explicit layout metadata.
    half = warp.shape[1] // 2
    a = np.asarray(prediction["keypoints0_orig"], dtype=np.float64)
    b = np.asarray(prediction["keypoints1_orig"], dtype=np.float64)
    b_hat = _sample_flow(warp[:, :half, 2:4], a, reference_shape)
    a_hat = _sample_flow(warp[:, half:, :2], b, source_shape)
    a_size = np.asarray(reference_shape[1::-1], dtype=np.float64)
    b_size = np.asarray(source_shape[1::-1], dtype=np.float64)
    a_back = (a_hat + 1) * a_size / 2 - 0.5
    b_back = (b_hat + 1) * b_size / 2 - 0.5
    a_error = np.linalg.norm(a_back - a, axis=1) / np.linalg.norm(a_size)
    b_error = np.linalg.norm(b_back - b, axis=1) / np.linalg.norm(b_size)
    return np.maximum(a_error, b_error)


def pair_seeds(base_seed, pair_id, pair_index=0):
    if pair_id:
        offset = int.from_bytes(
            hashlib.sha256(str(pair_id).encode()).digest()[:4], "little"
        )
        coarse = (int(base_seed) + offset) % (2**31 - 2)
    else:
        coarse = (int(base_seed) + 2 * int(pair_index)) % (2**31 - 2)
    return coarse, coarse + 1


def _affine_geometry(matrix):
    """Geometry of the matrix actually returned, independent of point support."""
    linear = np.asarray(matrix, dtype=np.float64)[:, :2]
    determinant = float(np.linalg.det(linear))
    return {
        "determinant": determinant,
        "singular_values": np.linalg.svd(linear, compute_uv=False).tolist(),
        "orientation_reversing": determinant < 0,
    }


def select_dense_valid(
    prediction, reference_shape, source_shape, reference_mask, source_mask, config
):
    """Apply support/cycle eligibility before spending the sparse match budget.

    Selecting first can discard every usable low-confidence correspondence
    even when the original dense prediction contains a distributed consensus.
    This operation reuses the same model output without another forward pass.
    """
    from .utils.match_selection import spatial_balanced_indices

    whole = prediction.get("whole_matcher_output", prediction)
    dense = whole.get("corresps", prediction.get("corresps", {}))
    if "warp" not in dense or "certainty" not in dense:
        return prediction
    warp, certainty = _numpy(dense["warp"]), _numpy(dense["certainty"])
    coords = warp.reshape(-1, 4)
    confidence = certainty.reshape(-1)
    a_size, b_size = np.asarray(reference_shape[1::-1]), np.asarray(source_shape[1::-1])
    a = (coords[:, :2] + 1) * a_size / 2 - 0.5
    b = (coords[:, 2:] + 1) * b_size / 2 - 0.5
    candidate = {
        "keypoints0_orig": a,
        "keypoints1_orig": b,
        "corresps": {"warp": warp, "certainty": certainty},
    }
    valid = sample_mask(reference_mask, a) & sample_mask(source_mask, b)
    cycles = cycle_errors(candidate, reference_shape, source_shape)
    cycle_limit = config.get("cycle_max_fraction", 0.02)
    if cycles is not None and cycle_limit is not None:
        valid &= np.isfinite(cycles) & (cycles <= float(cycle_limit))
    options = matching_options(config)
    selected, diagnostics = spatial_balanced_indices(
        warp,
        certainty,
        num=options["max_keypoints"],
        threshold=options["match_threshold"],
        grid_size=options["spatial_grid_size"],
        pool_factor=options["spatial_pool_factor"],
        valid_mask=valid,
    )
    diagnostics.update(
        selection_order="support_and_cycle_before_sparse_budget",
        dense_eligible_support_and_cycle=int(valid.sum()),
        dense_count=len(coords),
        coordinate_convention="opencv_pixel_center",
    )
    result = dict(prediction)
    result.update(
        keypoints0_orig=a[selected],
        keypoints1_orig=b[selected],
        mconf=confidence[selected],
        raw_confidence=confidence[selected],
        sample_indices=selected,
        selection_diagnostics=diagnostics,
        corresps=candidate["corresps"],
    )
    # Use the CPU copy for subsequent cycle checks, avoiding a second transfer.
    result["whole_matcher_output"] = {"corresps": candidate["corresps"]}
    return result


class _StageNotIdentifiable(ValueError):
    """Retain structured fit evidence when an attempted affine has no solution."""

    def __init__(self, message, stats, timing):
        super().__init__(message)
        self.stats, self.timing = stats, timing


_ADAPTIVE_CYCLE_LEVELS = ((0.02, 0.01), (0.05, 0.025), (0.1, 0.05), (None, 0.1))


def _cached_prediction(expert, reference, source, seed):
    """One expert call, with the reusable dense fields transferred to CPU once.

    The adaptive policy changes only CPU eligibility/selection/fitting. Keeping
    the original dense output is necessary: a strict level's sparse subset must
    never become the input to a more permissive level.
    """
    prediction, timing = expert.match(reference, source, seed, mode="off")
    cached = dict(prediction)
    whole = prediction.get("whole_matcher_output", prediction)
    dense = whole.get("corresps", prediction.get("corresps", {}))
    if dense:
        fields = {
            key: _numpy(value)
            for key, value in dense.items()
            if key in ("warp", "certainty")
        }
        cached["corresps"] = fields
        cached["whole_matcher_output"] = {"corresps": fields}
    for key in ("keypoints0_orig", "keypoints1_orig", "raw_confidence", "mconf"):
        if key in cached:
            cached[key] = _numpy(cached[key])
    available = cycle_errors(cached, reference.shape, source.shape) is not None
    return (cached, dict(timing)), available


def _adaptive_level(index, limit, weight_scale):
    return {
        "level": index,
        "cycle_max_fraction": limit,
        "cycle_weight_scale": weight_scale,
        "cycle_weighting": True,
        "attempts": [],
    }


def _adaptive_folder(artifact_dir, stage, index):
    if artifact_dir is None:
        return None
    return Path(artifact_dir) / f"{stage}_adaptive_cycle" / f"level_{index:02d}"


def _write_adaptive_json(path, value):
    if path is None:
        return
    import json

    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Cannot serialize {type(item).__name__}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=convert) + "\n")


def _adaptive_attempt(view, seed, status, stats=None, error=None, folder=None):
    attempt = {
        "view": view,
        "seed": int(seed),
        "status": status,
        "prediction_reused": True,
    }
    if stats is not None:
        for key in (
            "reason",
            "valid_matches",
            "n_valid",
            "n_inliers",
            "inliers",
            "cycle_filter_available",
            "cycle_max_fraction",
            "inlier_cycle_median_fraction",
            "matches_artifact",
            "dense_artifact",
        ):
            if key in stats:
                attempt[key] = stats[key]
        if folder is not None:
            path = Path(folder) / "fit_stats.json"
            _write_adaptive_json(path, stats)
            attempt["stats_artifact"] = str(path)
    if error is not None:
        attempt["error_type"] = type(error).__name__
        attempt["error"] = (stats or {}).get("reason") or str(error)
    return attempt


def _adaptive_metadata(stage, prediction_calls):
    known_forwards = all(
        call.get("forward_calls") is not None for call in prediction_calls
    )
    return {
        "enabled": True,
        "stage": stage,
        "selected_level": None,
        "selected_cycle_max_fraction": None,
        "selected_cycle_weight_scale": None,
        "levels": [],
        "expert_match_calls": len(prediction_calls),
        "prediction_forward_calls": (
            sum(call["forward_calls"] for call in prediction_calls)
            if known_forwards
            else None
        ),
        "prediction_forward_count_known": known_forwards,
        "prediction_calls": prediction_calls,
        "selection_policy": "First cycle level with an identifiable full affine; only candidates from that level may compete.",
        "cycle_unavailable_policy": "Skip finite cycle limits; only the explicit unvalidated None level may fit.",
        "registration_accuracy_validated": False,
        "full_affine_and_reflection_allowed": True,
    }


def _adaptive_single_stage(
    expert,
    reference,
    source,
    seed,
    reference_mask,
    source_mask,
    config,
    stage,
    artifact_dir,
    image_context=None,
    source_pose=None,
):
    wall = time.perf_counter()
    prediction_and_timing, available = _cached_prediction(
        expert, reference, source, seed
    )
    metadata = _adaptive_metadata(
        stage,
        [
            {
                "view": "stage_input",
                "seed": int(seed),
                "forward_calls": 1,
                "status": "completed",
                "cycle_available": available,
                "timing": prediction_and_timing[1],
            }
        ],
    )
    for index, (limit, weight_scale) in enumerate(_ADAPTIVE_CYCLE_LEVELS):
        level = _adaptive_level(index, limit, weight_scale)
        metadata["levels"].append(level)
        if limit is not None and not available:
            level["attempts"].append(
                {
                    "view": "stage_input",
                    "seed": int(seed),
                    "status": "skipped_cycle_unavailable",
                    "prediction_reused": True,
                }
            )
            level.update(successful_views=0, failed_views=0, skipped_views=1)
            continue
        level_config = dict(
            config,
            cycle_max_fraction=limit,
            cycle_weight_scale=weight_scale,
            cycle_weighting=True,
        )
        folder = _adaptive_folder(artifact_dir, stage, index)
        try:
            matrix, stats, timing = _stage(
                expert,
                reference,
                source,
                seed,
                reference_mask,
                source_mask,
                level_config,
                stage,
                folder,
                image_context=image_context,
                source_pose=source_pose,
                prediction_and_timing=prediction_and_timing,
            )
        except ValueError as error:
            failed_stats = getattr(error, "stats", None)
            level["attempts"].append(
                _adaptive_attempt(
                    "stage_input", seed, "failed", failed_stats, error, folder
                )
            )
            level.update(successful_views=0, failed_views=1, skipped_views=0)
            continue
        level["attempts"].append(
            _adaptive_attempt("stage_input", seed, "estimated", stats, folder=folder)
        )
        level.update(successful_views=1, failed_views=0, skipped_views=0)
        metadata.update(
            selected_level=index,
            selected_cycle_max_fraction=limit,
            selected_cycle_weight_scale=weight_scale,
            cycle_validation_available=available,
            hard_cycle_cutoff_applied=limit is not None and available,
        )
        stats["adaptive_cycle_filter"] = metadata
        _write_adaptive_json(
            (
                Path(artifact_dir) / f"{stage}_adaptive_cycle.json"
                if artifact_dir
                else None
            ),
            metadata,
        )
        timing = dict(
            timing,
            prediction_forward_calls=1,
            adaptive_cycle_wall_s=time.perf_counter() - wall,
            adaptive_cycle_fit_attempts=sum(
                item["failed_views"] + item["successful_views"]
                for item in metadata["levels"]
            ),
        )
        return matrix, stats, timing
    _write_adaptive_json(
        Path(artifact_dir) / f"{stage}_adaptive_cycle.json" if artifact_dir else None,
        metadata,
    )
    raise _StageNotIdentifiable(
        f"{stage} affine is not identifiable at any adaptive cycle level: {metadata}",
        {"adaptive_cycle_filter": metadata},
        prediction_and_timing[1],
    )


def _stage(
    expert,
    reference,
    source,
    seed,
    reference_mask,
    source_mask,
    config,
    stage,
    artifact_dir,
    image_context=None,
    source_pose=None,
    prediction_and_timing=None,
):
    if prediction_and_timing is None and config.get("adaptive_cycle_filter", False):
        return _adaptive_single_stage(
            expert,
            reference,
            source,
            seed,
            reference_mask,
            source_mask,
            config,
            stage,
            artifact_dir,
            image_context=image_context,
            source_pose=source_pose,
        )
    prediction, timing = (
        expert.match(reference, source, seed, mode="off")
        if prediction_and_timing is None
        else prediction_and_timing
    )
    if config.get("dense_reselection", True):
        prediction = select_dense_valid(
            prediction,
            reference.shape,
            source.shape,
            reference_mask,
            source_mask,
            config,
        )
    a = np.asarray(prediction["keypoints0_orig"], dtype=np.float64)
    b = np.asarray(prediction["keypoints1_orig"], dtype=np.float64)
    raw = prediction.get("raw_confidence", prediction.get("mconf"))
    confidence = np.asarray(_numpy(raw), dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.shape != (len(confidence), 2):
        raise ValueError("Matcher coordinates/confidence shapes disagree")
    finite = (
        np.isfinite(a).all(axis=1)
        & np.isfinite(b).all(axis=1)
        & np.isfinite(confidence)
    )
    reference_valid, source_valid = sample_mask(reference_mask, a), sample_mask(
        source_mask, b
    )
    threshold = float(config.get("match_threshold", 0.0))
    keep = finite & reference_valid & source_valid & (confidence > threshold)
    cycles = cycle_errors(prediction, reference.shape, source.shape)
    cycle_limit = config.get("cycle_max_fraction", 0.02)
    weighted = np.maximum(confidence, 0.0)
    if cycles is not None:
        if cycle_limit is not None:
            keep &= np.isfinite(cycles) & (cycles <= float(cycle_limit))
        if config.get("cycle_weighting", True):
            weighted *= np.exp(
                -np.minimum(cycles, 1.0) / float(config.get("cycle_weight_scale", 0.01))
            )
    options = dict(config.get("affine", {}))
    options.update(config.get(stage + "_affine", {}))

    def original_frame(matrix):
        return (
            matrix
            if source_pose is None
            else (np.vstack((matrix, [0, 0, 1])) @ source_pose)[:2]
        )

    def image_rank(matrix, point_stats):
        score = image_context.score(original_frame(matrix))
        return _joint_evidence_score(point_stats, score, config)

    matrix, stats = fit_affine(
        b,
        a,
        weighted,
        mask=keep,
        source_shape=source.shape,
        target_shape=reference.shape,
        seed=int(seed),
        options=options,
        candidate_scorer=image_rank if image_context is not None else None,
    )
    stats.update(
        matches_before_filter=len(a),
        foreground_matches=int((reference_valid & source_valid).sum()),
        valid_matches=int(keep.sum()),
        confidence_threshold=threshold,
        cycle_filter_available=cycles is not None,
        cycle_max_fraction=cycle_limit,
        cycle_median_fraction=(
            float(np.median(cycles[finite]))
            if cycles is not None and finite.any()
            else None
        ),
        confidence_semantics="original_dense_certainty",
        matcher_diagnostics=prediction.get(
            "selection_diagnostics", prediction.get("diagnostics", {})
        ),
    )
    inside = np.asarray(stats.get("inlier_mask", []), dtype=bool)
    stats["inlier_raw_confidence_mean"] = (
        float(confidence[inside].mean())
        if len(inside) == len(confidence) and inside.any()
        else None
    )
    stats["inlier_cycle_median_fraction"] = (
        float(np.median(cycles[inside]))
        if cycles is not None and len(inside) == len(cycles) and inside.any()
        else None
    )
    if matrix is not None and image_context is not None:
        # Keep initial NN-fit geometry separate when an image candidate changes
        # handedness/scale. Point consensus diagnostics continue to describe
        # the initial NN fit, while matrix geometry below describes the result.
        stats["point_estimate_geometry"] = _affine_geometry(matrix)
        stats["point_estimate_geometry_coordinate_domain"] = "stage_source_to_reference"
        original = original_frame(matrix)
        stats["image_evidence"] = image_context.score(original)
        stats["image_evidence_coordinate_domain"] = "original_source_to_reference"
    if matrix is not None:
        stats["matrix"] = np.asarray(matrix).tolist()
        stats.update(_affine_geometry(matrix))
        stats["matrix_coordinate_domain"] = "stage_source_to_reference"
    if artifact_dir:
        folder = Path(artifact_dir)
        folder.mkdir(parents=True, exist_ok=True)
        arrays = dict(
            reference_points=a,
            source_points=b,
            raw_confidence=confidence,
            fit_weights=weighted,
            valid_mask=keep,
            inlier_mask=np.asarray(stats.get("inlier_mask", []), dtype=bool),
        )
        if cycles is not None:
            arrays["cycle_fraction"] = cycles
        np.savez_compressed(folder / f"{stage}_matches.npz", **arrays)
        stats["matches_artifact"] = str(folder / f"{stage}_matches.npz")
        if config.get("save_dense", False):
            dense = prediction.get("whole_matcher_output", prediction).get(
                "corresps", {}
            )
            if dense:
                np.savez_compressed(
                    folder / f"{stage}_dense.npz",
                    **{
                        k: _numpy(v)
                        for k, v in dense.items()
                        if k in ("warp", "certainty")
                    },
                )
                stats["dense_artifact"] = str(folder / f"{stage}_dense.npz")
    # The full inlier mask is in the NPZ; keep metrics compact.
    stats.pop("inlier_mask", None)
    if matrix is None:
        raise _StageNotIdentifiable(
            f"{stage} affine is not identifiable: {stats}", stats, timing
        )
    return np.asarray(matrix, dtype=np.float64), stats, timing


def _point_evidence_score(stats):
    count = int(stats.get("n_inliers", stats.get("inliers", 0)))
    source_area = stats.get("source_support", {}).get(
        "convex_hull_fraction_of_domain", 0.0
    )
    target_area = stats.get("target_support", {}).get(
        "convex_hull_fraction_of_domain", 0.0
    )
    spread = math.sqrt(max(0.0, min(source_area, target_area)))
    evidence = min(1.0, count / 128.0)
    consensus = max(0.0, float(stats.get("balanced_consensus_score", 0.0)))
    return consensus * spread * evidence


def _joint_evidence_score(point_stats, image_stats, config):
    if image_stats.get("score") is None:
        return float("nan")
    fraction = float(config.get("image_score_weight", 0.5))
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("image_score_weight must be in [0,1]")
    point = max(1e-12, _point_evidence_score(point_stats))
    image = max(1e-12, float(image_stats["score"]))
    return point ** (1 - fraction) * image**fraction


def coarse_evidence_score(stats, config=None):
    """Rank using full-domain image evidence and distributed match support."""
    config = config or {}
    if "image_evidence" in stats:
        score = _joint_evidence_score(stats, stats["image_evidence"], config)
    else:
        score = _point_evidence_score(stats)
    # Spatial balancing normalizes fit weights inside each cell. Consequently
    # its consensus score cannot distinguish a view whose *every* match has a
    # large forward/backward disagreement from one with reliable correspondences.
    # Keep absolute cycle evidence when comparing views, without discarding any
    # correspondence or restricting the resulting affine geometry.
    scale = config.get("coarse_cycle_rank_scale")
    if scale is not None:
        scale = float(scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("coarse_cycle_rank_scale must be positive and finite")
        cycle = stats.get("inlier_cycle_median_fraction")
        if cycle is not None:
            if not math.isfinite(float(cycle)) or cycle < 0:
                return float("-inf")
            score *= math.exp(-min(float(cycle), 1.0) / scale)
    return score


def _coarse_stage(
    expert,
    reference,
    source,
    seed,
    reference_mask,
    source_mask,
    config,
    artifact_dir,
    image_context=None,
    moment_context=None,
):
    moment_enabled = bool(config.get("coarse_moment_search", False))
    if not config.get("coarse_pose_search", False) and not moment_enabled:
        return _stage(
            expert,
            reference,
            source,
            seed,
            reference_mask,
            source_mask,
            config,
            "coarse",
            artifact_dir,
            image_context=image_context,
        )
    from .utils.pose_search import coarse_pose_views, compose_view_affine

    search_wall = time.perf_counter()
    candidates, failures = [], []
    views = [
        (name, view, pose, "lossless_pose")
        for name, view, pose in coarse_pose_views(source)
    ]
    moment_metadata = {
        "enabled": moment_enabled,
        "status": "disabled",
        "proposals": [],
        "note": "Moment affines propose temporary matching views only; each selected view must run the same coarse NN and a new full-affine fit. They are never accepted directly.",
    }
    if moment_enabled:
        topk = config.get("coarse_moment_topk", 2)
        if (
            isinstance(topk, bool)
            or not isinstance(topk, (int, np.integer))
            or topk < 1
        ):
            raise ValueError("coarse_moment_topk must be a positive integer")
        moment_metadata.update(
            status="not_assessable",
            requested_topk=int(topk),
            ranking="input_image_evidence_on_original_inputs_only",
            coordinate_domain="original_source_to_reference_canvas",
        )
        proposer = moment_context if moment_context is not None else image_context
        if proposer is None:
            moment_metadata["reason"] = (
                "No original-input image context for moment proposal ranking"
            )
        else:
            from .utils.pose_search import foreground_moment_affines

            try:
                proposals = foreground_moment_affines(reference_mask, source_mask)
            except (ValueError, np.linalg.LinAlgError) as error:
                proposals = []
                moment_metadata["reason"] = str(error)
            eligible = []
            for index, (name, pose) in enumerate(proposals):
                pose = np.asarray(pose, dtype=np.float64)
                proposal = {
                    "view": name,
                    "original_source_to_view": pose.tolist(),
                    "selected_for_coarse_nn": False,
                    "image_score": None,
                }
                try:
                    evidence = proposer.score(pose[:2])
                    score = evidence.get("score")
                    if (
                        score is not None
                        and np.isfinite(score)
                        and evidence.get("evaluable", True)
                    ):
                        proposal.update(image_score=float(score), status="evaluable")
                        eligible.append((float(score), index, name, pose, proposal))
                    else:
                        proposal.update(
                            status="not_assessable",
                            reason=evidence.get("reason", evidence.get("status")),
                        )
                except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
                    proposal.update(status="not_assessable", reason=str(error))
                moment_metadata["proposals"].append(proposal)
            eligible.sort(key=lambda value: (-value[0], value[1]))
            for _, _, name, pose, proposal in eligible[: int(topk)]:
                view = cv2.warpAffine(
                    source,
                    pose[:2],
                    reference.shape[1::-1],
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                proposal.update(
                    selected_for_coarse_nn=True,
                    coarse_nn_seed=pair_seeds(seed, name)[0],
                    temporary_view_shape=list(view.shape),
                    resampling="cv2_linear_black_canvas",
                )
                views.append((name, view, pose, "foreground_moment_resampled"))
            moment_metadata.update(
                status="proposed" if eligible else "not_assessable",
                selected_for_coarse_nn=min(len(eligible), int(topk)),
            )
    adaptive = bool(config.get("adaptive_cycle_filter", False))
    cached, adaptive_metadata = {}, None
    if adaptive:
        prediction_calls = []
        for name, view, pose, family in views:
            candidate_seed, _ = pair_seeds(seed, name)
            call = {
                "view": name,
                "view_family": family,
                "seed": candidate_seed,
                "expert_match_calls": 1,
            }
            try:
                prediction_and_timing, available = _cached_prediction(
                    expert, reference, view, candidate_seed
                )
                cached[name] = (prediction_and_timing, available, None)
                call.update(
                    status="completed",
                    forward_calls=1,
                    cycle_available=available,
                    timing=prediction_and_timing[1],
                )
            except ValueError as error:
                cached[name] = (None, False, error)
                call.update(
                    status="failed",
                    forward_calls=None,
                    cycle_available=False,
                    error=str(error),
                    forward_count_note="The expert call failed; its internal network forward count is unknown.",
                )
            prediction_calls.append(call)
        adaptive_metadata = _adaptive_metadata("coarse", prediction_calls)
    # The non-adaptive path deliberately keeps the original per-view call and
    # configuration. In adaptive mode *all views* are considered at a cycle
    # level before any view is allowed to use the next, looser level.
    levels = _ADAPTIVE_CYCLE_LEVELS if adaptive else ((None, None),)
    for index, (limit, weight_scale) in enumerate(levels):
        candidates, failures = [], []
        level = _adaptive_level(index, limit, weight_scale) if adaptive else None
        if adaptive:
            adaptive_metadata["levels"].append(level)
        level_config = (
            dict(
                config,
                cycle_max_fraction=limit,
                cycle_weight_scale=weight_scale,
                cycle_weighting=True,
            )
            if adaptive
            else config
        )
        for name, view, pose, family in views:
            candidate_seed, _ = pair_seeds(seed, name)
            prediction_and_timing = None
            if adaptive:
                prediction_and_timing, available, forward_error = cached[name]
                if forward_error is not None:
                    level["attempts"].append(
                        {
                            "view": name,
                            "seed": candidate_seed,
                            "status": "forward_failed",
                            "error": str(forward_error),
                            "prediction_reused": False,
                        }
                    )
                    failures.append(
                        {
                            "view": name,
                            "view_family": family,
                            "error": str(forward_error),
                            "seed": candidate_seed,
                        }
                    )
                    continue
                if limit is not None and not available:
                    level["attempts"].append(
                        {
                            "view": name,
                            "seed": candidate_seed,
                            "status": "skipped_cycle_unavailable",
                            "prediction_reused": True,
                        }
                    )
                    continue
                folder = _adaptive_folder(artifact_dir, "coarse", index)
                folder = (
                    folder / "coarse_candidates" / name if folder is not None else None
                )
            else:
                folder = (
                    Path(artifact_dir) / "coarse_candidates" / name
                    if artifact_dir
                    else None
                )
            try:
                matrix, stats, timing = _stage(
                    expert,
                    reference,
                    view,
                    candidate_seed,
                    reference_mask,
                    foreground_support(view),
                    level_config,
                    "coarse",
                    folder,
                    image_context=image_context,
                    source_pose=pose,
                    prediction_and_timing=prediction_and_timing,
                )
            except ValueError as error:
                failures.append(
                    {
                        "view": name,
                        "view_family": family,
                        "error": str(error),
                        "seed": candidate_seed,
                    }
                )
                if adaptive:
                    level["attempts"].append(
                        _adaptive_attempt(
                            name,
                            candidate_seed,
                            "failed",
                            getattr(error, "stats", None),
                            error,
                            folder,
                        )
                    )
                continue
            if adaptive:
                level["attempts"].append(
                    _adaptive_attempt(
                        name, candidate_seed, "estimated", stats, folder=folder
                    )
                )
            original_matrix = compose_view_affine(matrix, pose)
            stats["point_diagnostics_coordinate_domain"] = "view_pixels"
            stats.update(
                view=name,
                view_family=family,
                view_to_reference_matrix=matrix.tolist(),
                original_source_to_view=pose.tolist(),
                coordinate_domain="original_source_to_reference",
                matrix_coordinate_domain="original_source_to_reference",
                matrix=original_matrix.tolist(),
                original_source_determinant=float(
                    np.linalg.det(original_matrix[:, :2])
                ),
                **_affine_geometry(original_matrix),
            )
            candidates.append(
                (
                    coarse_evidence_score(stats, config),
                    name,
                    original_matrix,
                    stats,
                    timing,
                )
            )
        if adaptive:
            level.update(
                successful_views=len(candidates),
                failed_views=len(failures),
                skipped_views=sum(
                    attempt["status"] == "skipped_cycle_unavailable"
                    for attempt in level["attempts"]
                ),
                fit_attempts=sum(
                    attempt["status"] in ("estimated", "failed")
                    for attempt in level["attempts"]
                ),
            )
            if candidates:
                adaptive_metadata.update(
                    selected_level=index,
                    selected_cycle_max_fraction=limit,
                    selected_cycle_weight_scale=weight_scale,
                    cycle_validation_available=limit is not None,
                )
        if candidates or not adaptive:
            break
    if not candidates:
        if artifact_dir:
            import json

            folder = Path(artifact_dir)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "coarse_candidates_failed.json").write_text(
                json.dumps(failures, indent=2) + "\n"
            )
        if adaptive:
            _write_adaptive_json(
                (
                    Path(artifact_dir) / "coarse_adaptive_cycle.json"
                    if artifact_dir
                    else None
                ),
                adaptive_metadata,
            )
            raise _StageNotIdentifiable(
                "coarse affine is not identifiable in any proposed matching view at any adaptive cycle level",
                {"adaptive_cycle_filter": adaptive_metadata},
                {},
            )
        raise ValueError(
            "coarse affine is not identifiable in any proposed matching view"
        )
    # Fixed view order resolves exact ties. Full affine/reflection capability
    # is retained for every candidate, including the original view.
    candidates.sort(key=lambda value: value[0], reverse=True)
    score, name, matrix, stats, timing = candidates[0]
    if adaptive:
        # None means no hard cycle cutoff, even though available cycle values
        # still weight the fit. Missing cycle output remains explicitly visible.
        selected_available = cached[name][1]
        adaptive_metadata["cycle_validation_available"] = selected_available
        adaptive_metadata["hard_cycle_cutoff_applied"] = (
            adaptive_metadata["selected_cycle_max_fraction"] is not None
        )
        stats["adaptive_cycle_filter"] = adaptive_metadata
        _write_adaptive_json(
            Path(artifact_dir) / "coarse_adaptive_cycle.json" if artifact_dir else None,
            adaptive_metadata,
        )
    stats["pose_search"] = {
        "selected_view": name,
        "selected_score": score,
        "score_definition": (
            "geometric mean of distributed point support and input-image evidence"
            if image_context is not None
            else "balanced_consensus * sqrt(min_hull_fraction) * min(1,inliers/128)"
        ),
        "candidate_scores": [
            {
                "view": n,
                "score": s,
                "inliers": int(d.get("n_inliers", 0)),
                "view_family": d.get("view_family"),
                "seed": d.get("seed"),
                "original_source_to_view": d.get("original_source_to_view"),
                "original_source_matrix": m.tolist(),
                "timing": t,
            }
            for s, n, m, d, t in candidates
        ],
        "failed_candidates": failures,
        "absolute_cycle_rank_scale": config.get("coarse_cycle_rank_scale"),
        "absolute_cycle_rank_note": "Optional exp(-inlier median cycle fraction / scale); no hard point or affine restriction.",
        "moment_search": moment_metadata,
        "no_landmarks_or_reference_method_used_for_selection": True,
    }
    timing = dict(
        timing,
        pose_search_wall_s=time.perf_counter() - search_wall,
        pose_candidates_tried=len(candidates) + len(failures),
    )
    if adaptive:
        timing.update(
            prediction_forward_calls=adaptive_metadata["prediction_forward_calls"],
            expert_match_calls=adaptive_metadata["expert_match_calls"],
            adaptive_cycle_fit_attempts=sum(
                level["fit_attempts"] for level in adaptive_metadata["levels"]
            ),
            prediction_forward_timing_by_view=[
                {"view": call["view"], "timing": call.get("timing")}
                for call in adaptive_metadata["prediction_calls"]
            ],
        )
    return matrix, stats, timing


def align_pair(
    coarse,
    fine,
    reference_rgb,
    source_rgb,
    base_seed,
    pair_index=0,
    config=None,
    artifact_dir=None,
):
    """Run the production two-expert / two-full-affine pipeline.

    Experts implement match(reference_RGB, source_RGB, seed, mode='off') and
    return (matching_dictionary, timing_dictionary). No accuracy claim follows
    from cycle consistency, spatial support, or cross-run agreement alone.
    """
    wall, cpu = time.perf_counter(), time.process_time()
    config = normalize_alignment_config(config)
    reference = np.asarray(reference_rgb)
    source = np.asarray(source_rgb)
    reference_mask, source_mask = foreground_support(reference), foreground_support(
        source
    )
    global_image_context, coarse_image_context = None, None
    image_enabled = bool(config.get("image_evidence", False))
    moment_enabled = bool(config.get("coarse_moment_search", False))
    if image_enabled or moment_enabled:
        from .utils.image_evidence import AlignmentEvidence

        global_image_context = AlignmentEvidence(
            reference, source, max_size=int(config.get("image_evidence_max_size", 512))
        )
        if image_enabled and config.get("coarse_image_evidence", True):
            coarse_image_context = global_image_context
    cseed, fseed = pair_seeds(base_seed, config.get("pair_id"), pair_index)
    matrix, cstats, ctime = _coarse_stage(
        coarse,
        reference,
        source,
        cseed,
        reference_mask,
        source_mask,
        config,
        artifact_dir,
        image_context=coarse_image_context,
        moment_context=global_image_context if moment_enabled else None,
    )
    dsize = reference.shape[1::-1]
    aligned = cv2.warpAffine(
        source,
        matrix,
        dsize,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    aligned_support = cv2.warpAffine(
        source_mask,
        matrix,
        dsize,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    fine_image_context = (
        global_image_context
        if image_enabled and config.get("fine_image_evidence", True)
        else None
    )
    refined, fstats, ftime = _stage(
        fine,
        reference,
        aligned,
        fseed,
        reference_mask,
        aligned_support,
        config,
        "fine",
        artifact_dir,
        image_context=fine_image_context,
        source_pose=(
            np.vstack((matrix, [0, 0, 1])) if fine_image_context is not None else None
        ),
    )
    total = (np.vstack((refined, [0, 0, 1])) @ np.vstack((matrix, [0, 0, 1])))[:2]
    if not np.isfinite(total).all():
        raise FloatingPointError("Nonfinite composed affine")
    total_support = cv2.warpAffine(source_mask, total, dsize, flags=cv2.INTER_NEAREST)
    sequential_support = cv2.warpAffine(
        aligned_support, refined, dsize, flags=cv2.INTER_NEAREST
    )
    total_count = int(np.count_nonzero(total_support))
    support = {
        "reference_foreground_pixels": int(reference_mask.sum()),
        "source_foreground_pixels": int(source_mask.sum()),
        "coarse_visible_foreground_pixels": int(aligned_support.sum()),
        "final_total_transform_foreground_pixels": total_count,
        "final_two_stage_foreground_pixels": int(sequential_support.sum()),
        "final_visible_support_fraction": float(
            np.count_nonzero(total_support & sequential_support) / max(1, total_count)
        ),
        "note": "Total-transform projection can include tissue cropped before fine; masks distinguish the observed support.",
    }
    if artifact_dir:
        folder = Path(artifact_dir)
        for name, mask in [
            ("reference", reference_mask),
            ("source", source_mask),
            ("coarse", aligned_support),
            ("final_two_stage", sequential_support),
            ("final_total_transform", total_support),
        ]:
            cv2.imwrite(str(folder / f"{name}_support.png"), mask * 255)
        support["artifact_dir"] = str(folder)
    return {
        "sampling_seed": int(base_seed),
        "actual_coarse_seed": int(cstats.get("seed", cseed)),
        "actual_fine_seed": fseed,
        "seed_policy": (
            "pair_identity_sha256" if config.get("pair_id") else "legacy_pair_index"
        ),
        "coarse_matrix": matrix.tolist(),
        "fine_matrix": refined.tolist(),
        "matrix": total.tolist(),
        "coarse": cstats,
        "fine": fstats,
        "support": support,
        "finite": True,
        "determinant": float(np.linalg.det(total[:, :2])),
        "full_affine_and_reflection_allowed": True,
        "wall_s": time.perf_counter() - wall,
        "cpu_process_s": time.process_time() - cpu,
        "timing": {"coarse": ctime, "fine": ftime},
    }
