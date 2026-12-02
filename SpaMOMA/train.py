"""One training entry point for the CLI and the notebook API.

This module deliberately imports no scientific packages until a stage starts,
so configuration validation and ``--dry-run`` also work on a login node.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as _datetime
import gc
import hashlib
import json
import math
import os

# Set before any lazy torch import initializes a CUDA/cuBLAS context.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
import uuid
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE_NAMES = ("coarse", "fine")
TRAINING_OPTIONS = frozenset(
    {
        "amp_dtype",
        "angle_jitter",
        "background_min_variance",
        "batch_size",
        "bn_layers_eval",
        "cache_dino_features",
        "cache_images",
        "checkpoint_dir",
        "checkpoint_save_step",
        "clean_teacher_weight",
        "cnn_lr",
        "decoder_lr",
        "deterministic",
        "device",
        "dinov2_path",
        "epoch_angle_config",
        "epochs",
        "flip_prob",
        "foreground_black_threshold",
        "foreground_white_threshold",
        "freeze_cnn",
        "gpu_id",
        "gradient_clip",
        "img_paths",
        "independent_viewports",
        "learning_rate",
        "log_flag",
        "lr_decay_gamma",
        "lr_decay_steps",
        "lr_floor_schedule",
        "mask_background",
        "max_steps",
        "min_epochs",
        "min_learning_rate",
        "model_factory",
        "num_workers",
        "patience",
        "preservation_tolerance_px",
        "preservation_validation",
        "pretrained_path",
        "quality_weight",
        "regional_weight",
        "resize",
        "resume_path",
        "seed",
        "spread_weight",
        "strict_reproducibility",
        "support_signed_palette",
        "use_channel_shuffle",
        "use_color_aug",
        "validation_angles",
        "validation_every",
        "validation_img_paths",
        "validation_samples",
        "validation_seed",
        "weight_decay",
        "white_augmentation_padding",
    }
)


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n"
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def source_manifest():
    """Identify the actual imported source, not an inferred PYTHONPATH target."""
    digests = {}
    for path in sorted((PROJECT_ROOT / "SpaMOMA").rglob("*.py")):
        digests[str(path.relative_to(PROJECT_ROOT))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    digest = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    return {
        "project_root": str(PROJECT_ROOT),
        "source_sha256": digest,
        "files": digests,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "argv": sys.argv,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def assert_source_root(expected_root=None):
    if (
        expected_root is not None
        and Path(expected_root).expanduser().resolve() != PROJECT_ROOT
    ):
        raise RuntimeError(
            f"Imported SpaMOMA from {PROJECT_ROOT}; expected {Path(expected_root).expanduser().resolve()}. "
            "Start the command from the intended repository root."
        )


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def selected_recipe():
    return json.loads(Path(__file__).with_name("recipe.json").read_text())


def angle_schedule(stages, epochs, repeat_per_angle=None):
    """Keep the selected curriculum intact when a caller changes the run length."""
    _positive_int(epochs, "epochs")
    result = []
    for stage in stages:
        if stage["start"] >= epochs:
            break
        angles = stage["angles"]
        if repeat_per_angle is not None:
            angles = list(dict.fromkeys(angles)) * _positive_int(
                repeat_per_angle, "repeat_per_angle"
            )
        result.append(
            dict(start=stage["start"], end=min(stage["end"], epochs - 1), angles=angles)
        )
    result[-1]["end"] = epochs - 1
    return result


def build_training_configs(
    reference_path,
    img_paths,
    output_dir,
    coarse_epochs=100,
    fine_epochs=120,
    batch_size=4,
    repeat_per_angle=None,
    coarse_checkpoint_save_step=None,
    fine_checkpoint_save_step=None,
    coarse_gpu=0,
    fine_gpu=None,
    parallel_mode=False,
    seed=42,
    run_id=None,
    expected_source_root=None,
    trainer_options=None,
    coarse_options=None,
    fine_options=None,
    cnn_lr=None,
    decoder_lr=None,
    freeze_cnn=None,
    support_signed_palette=None,
    independent_viewports=None,
):
    """Build the same stage configuration used by ``SpaMOMA.train`` and the CLI."""
    _positive_int(batch_size, "batch_size")
    _positive_int(fine_epochs, "fine_epochs")
    images = [str(Path(path).expanduser().resolve()) for path in img_paths]
    reference = str(Path(reference_path).expanduser().resolve())
    if not images or reference not in images:
        raise ValueError("img_paths must include the reference image")
    if len(images) != len(set(images)):
        raise ValueError("img_paths contains duplicate images")
    fine_gpu = coarse_gpu if fine_gpu is None else fine_gpu
    shared = copy.deepcopy(trainer_options or {})
    for key, value in (
        ("cnn_lr", cnn_lr),
        ("decoder_lr", decoder_lr),
        ("freeze_cnn", freeze_cnn),
        ("support_signed_palette", support_signed_palette),
        ("independent_viewports", independent_viewports),
    ):
        if value is not None:
            if key in shared and shared[key] != value:
                raise ValueError(
                    f"Conflicting {key} in explicit arguments and trainer_options"
                )
            shared[key] = value
    device_override = shared.pop("device", None)
    stages = selected_recipe()["stages"]
    weights = Path(__file__).resolve().parent / "check_points"
    images = [reference] + [image for image in images if image != reference]
    for name, epochs, gpu, steps, overrides in (
        (
            "coarse",
            coarse_epochs,
            coarse_gpu,
            coarse_checkpoint_save_step,
            coarse_options,
        ),
        ("fine", fine_epochs, fine_gpu, fine_checkpoint_save_step, fine_options),
    ):
        stage = stages[name]
        stage.update(
            img_paths=[reference] if name == "coarse" else images,
            log_flag=name,
            device=device_override or f"cuda:{gpu}",
            epochs=epochs,
            batch_size=batch_size,
            seed=seed + (name == "fine"),
            epoch_angle_config=angle_schedule(
                stage["epoch_angle_config"], epochs, repeat_per_angle
            ),
            pretrained_path=str(weights / "roma_outdoor.pth"),
            dinov2_path=str(weights / "dinov2_vitl14_pretrain.pth"),
        )
        if steps is not None:
            stage["checkpoint_save_step"] = steps
        stage.update(copy.deepcopy(shared))
        stage.update(copy.deepcopy(overrides or {}))
    return {
        "output_dir": str(Path(output_dir).expanduser().resolve()),
        "run_id": run_id,
        "expected_source_root": expected_source_root,
        "parallel_mode": parallel_mode,
        "repeat_per_angle": repeat_per_angle,
        "stages": stages,
    }


def normalize_training_config(config):
    config = copy.deepcopy(config)
    if "stages" not in config:
        return build_training_configs(**config)
    if not isinstance(config["stages"], dict) or not config["stages"]:
        raise ValueError(
            "stages must be a non-empty mapping of stage name to trainer options"
        )
    unknown = set(config["stages"]) - set(STAGE_NAMES)
    if unknown:
        raise ValueError(f"Unknown training stages: {sorted(unknown)}")
    if "output_dir" not in config:
        raise ValueError("output_dir is required")
    config["output_dir"] = str(Path(config["output_dir"]).expanduser().resolve())
    return config


def _validate_stage(name, options):
    unknown = set(options) - TRAINING_OPTIONS
    if unknown:
        raise ValueError(f"Unknown {name} training options: {sorted(unknown)}")
    from .utils.lr_schedule import normalize_lr_floor_schedule

    normalize_lr_floor_schedule(
        options.get("lr_floor_schedule"), options.get("min_learning_rate", 1e-6)
    )
    weight = options.get("clean_teacher_weight", 0.0)
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not 0 <= weight <= 1
        or weight
        and (name != "coarse" or not options.get("white_augmentation_padding"))
    ):
        raise ValueError(
            "clean teacher requires direct coarse training with white support padding"
        )
    spread = options.get("spread_weight", 0.0)
    if (
        isinstance(spread, bool)
        or not isinstance(spread, (int, float))
        or not 0 <= spread <= 1
        or (spread and name != "coarse")
    ):
        raise ValueError(
            f"{name}: spread_weight must be in [0, 1] and used only for coarse"
        )
    quality = options.get("quality_weight", 0.0)
    if (
        isinstance(quality, bool)
        or not isinstance(quality, (int, float))
        or not 0 <= quality <= 1
    ):
        raise ValueError(f"{name}: quality_weight must be in [0, 1]")
    regional = options.get("regional_weight", 0.0)
    if (
        isinstance(regional, bool)
        or not isinstance(regional, (int, float))
        or not 0 <= regional <= 1
        or (regional and name != "coarse")
    ):
        raise ValueError(
            f"{name}: regional_weight must be in [0, 1] and used only for coarse"
        )
    if type(options.get("white_augmentation_padding", False)) is not bool:
        raise ValueError("white_augmentation_padding must be a boolean")
    if (
        options.get("independent_viewports") is not None
        and type(options["independent_viewports"]) is not bool
    ):
        raise ValueError(f"{name}: independent_viewports must be a bool or None")
    if type(options.get("support_signed_palette", False)) is not bool:
        raise ValueError(f"{name}: support_signed_palette must be a bool")
    _positive_int(options.get("epochs"), f"{name}.epochs")
    _positive_int(options.get("batch_size", 4), f"{name}.batch_size")
    cnn_lr, decoder_lr = options.get("cnn_lr"), options.get("decoder_lr")
    if cnn_lr is not None or decoder_lr is not None:
        if cnn_lr is None or decoder_lr is None:
            raise ValueError(f"{name}: cnn_lr and decoder_lr must be supplied together")
        if any(
            isinstance(lr, bool)
            or not isinstance(lr, (int, float))
            or not math.isfinite(lr)
            or lr <= 0
            for lr in (cnn_lr, decoder_lr)
        ):
            raise ValueError(
                f"{name}: cnn_lr and decoder_lr must be finite and positive"
            )
        if not options.get("bn_layers_eval", True):
            raise ValueError(
                f"{name}: grouped CNN/decoder training requires bn_layers_eval=True"
            )
        floor = options.get("min_learning_rate", 1e-6)
        if not 0 < floor <= decoder_lr:
            raise ValueError(
                f"{name}: min_learning_rate must be positive and <= decoder_lr"
            )
    for key in ("freeze_cnn",):
        if options.get(key) is not None and not isinstance(options[key], bool):
            raise ValueError(f"{name}: {key} must be a boolean")
    paths = options.get("img_paths", [])
    if not paths:
        raise ValueError(f"{name}.img_paths must not be empty")
    for path in paths:
        if not Path(path).expanduser().is_file():
            raise FileNotFoundError(f"{name}: input image does not exist: {path}")
    for key in ("pretrained_path", "dinov2_path", "resume_path"):
        path = options.get(key)
        if path is not None and not Path(path).expanduser().is_file():
            raise FileNotFoundError(f"{name}: {key} does not exist: {path}")
    schedule = options.get("epoch_angle_config")
    if not schedule:
        raise ValueError(f"{name}.epoch_angle_config must not be empty")
    coverage = [0] * options["epochs"]
    for stage in schedule:
        if not stage.get("angles"):
            raise ValueError(f"{name}: angle stage is empty")
        start, end = stage["start"], stage["end"]
        if not isinstance(start, int) or not isinstance(end, int) or start > end:
            raise ValueError(
                f"{name}: invalid inclusive angle interval {start!r}, {end!r}"
            )
        for epoch in range(max(0, start), min(options["epochs"] - 1, end) + 1):
            coverage[epoch] += 1
    if any(count != 1 for count in coverage):
        raise ValueError(f"{name}: angle schedule must cover every epoch exactly once")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def run_stage(name, options, log_path=None, stage_runner=None):
    """Run exactly one independently initialized adaptation expert."""
    if name not in STAGE_NAMES:
        raise ValueError(f"Unknown stage: {name}")
    _validate_stage(name, options)
    if stage_runner is None:
        from .adaptation import run_adaptation

        stage_runner = run_adaptation

    def execute():
        result = stage_runner(**options)
        if not isinstance(result, dict) or not result.get("last_path"):
            raise RuntimeError(f"{name} trainer did not return a terminal checkpoint")
        if not Path(result["last_path"]).is_file():
            raise RuntimeError(
                f"{name} trainer reported a missing terminal checkpoint: {result['last_path']}"
            )
        return result

    if log_path is None:
        return execute()
    with Path(log_path).open("a", buffering=1) as log:
        with (
            contextlib.redirect_stdout(_Tee(sys.stdout, log)),
            contextlib.redirect_stderr(_Tee(sys.stderr, log)),
        ):
            print(f"Starting {name} stage using {PROJECT_ROOT}", flush=True)
            result = execute()
            print(f"Finished {name}: terminal={result['last_path']}", flush=True)
            return result


def _cleanup_cuda():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stop_workers(workers):
    for process in workers.values():
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for process in workers.values():
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def _run_parallel(stages, run_dir):
    workers, logs = {}, []
    results = {}
    try:
        for name, options in stages.items():
            stage_path = run_dir / f"{name}_config.json"
            result_path = run_dir / f"{name}_result.json"
            _atomic_json(stage_path, {"name": name, "options": options})
            log = (run_dir / f"{name}_adapt.log").open("a", buffering=1)
            logs.append(log)
            env = os.environ.copy()
            if options.get("strict_reproducibility"):
                env.update(
                    PYTHONHASHSEED="0",
                    CUBLAS_WORKSPACE_CONFIG=":4096:8",
                    OMP_NUM_THREADS="4",
                    MKL_NUM_THREADS="4",
                    OPENBLAS_NUM_THREADS="1",
                )
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (str(PROJECT_ROOT), env.get("PYTHONPATH")))
            )
            workers[name] = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "SpaMOMA.train",
                    "--stage-config",
                    str(stage_path),
                    "--stage-result",
                    str(result_path),
                    "--expected-source-root",
                    str(PROJECT_ROOT),
                ],
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        pending = set(workers)
        while pending:
            for name in tuple(pending):
                code = workers[name].poll()
                if code is None:
                    continue
                if code:
                    log_path = run_dir / f"{name}_adapt.log"
                    tail = log_path.read_text(errors="replace").splitlines()[-8:]
                    raise RuntimeError(
                        f"{name} exited with status {code}. See {log_path}\n"
                        + "\n".join(tail)
                    )
                result_path = run_dir / f"{name}_result.json"
                if not result_path.is_file():
                    raise RuntimeError(
                        f"{name} stage completed without a result manifest"
                    )
                results[name] = json.loads(result_path.read_text())
                pending.remove(name)
            if pending:
                time.sleep(0.2)
        return results
    except BaseException:
        _stop_workers(workers)
        raise
    finally:
        for log in logs:
            log.close()


def _execution_mode(config):
    requested = config.get("parallel_mode", False)
    if type(requested) is not bool and requested != "single_gpu":
        raise ValueError('parallel_mode must be False, True, or "single_gpu"')
    stages = config["stages"]
    if requested is False or len(stages) == 1:
        return "sequential"
    devices = {str(stage.get("device", "cuda:0")) for stage in stages.values()}
    if requested is True and len(devices) == 1:
        warnings.warn(
            "coarse and fine share a device; running both stages sequentially",
            RuntimeWarning,
        )
        return "sequential"
    if any(not re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device) for device in devices):
        raise ValueError("parallel training requires explicit cuda:N devices")
    if requested == "single_gpu":
        if len(devices) != 1:
            raise ValueError(
                'parallel_mode="single_gpu" requires coarse and fine to use the same GPU'
            )
        return "single_gpu_parallel"
    return "parallel"


def run_training(config, stage_runner=None):
    """Train the configured experts, fail on any stage error, return their paths.

    ``stage_runner`` is an optional injection point for lightweight integration
    tests. Production always calls the shared ``run_adaptation`` implementation.
    """
    config = normalize_training_config(config)
    assert_source_root(config.get("expected_source_root"))
    stages = {
        name: copy.deepcopy(config["stages"][name])
        for name in STAGE_NAMES
        if name in config["stages"]
    }
    for name, options in stages.items():
        _validate_stage(name, options)
    execution_mode = _execution_mode(config)
    parallel = execution_mode != "sequential"
    if parallel and stage_runner is not None:
        raise ValueError(
            "stage_runner injection is supported only for sequential execution"
        )
    output_dir = Path(config["output_dir"])
    run_id = config.get("run_id") or (
        _datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    )
    if not isinstance(run_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", run_id
    ):
        raise ValueError(
            "run_id must be a simple directory name containing letters, numbers, dots, underscores or hyphens"
        )
    run_dir = output_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    for name, options in stages.items():
        options["checkpoint_dir"] = str(run_dir / f"{name}_model")
    config["stages"] = stages
    config["run_id"] = run_id
    _atomic_json(run_dir / "config.json", config)
    _atomic_json(run_dir / "source_manifest.json", source_manifest())
    manifest = {
        "status": "running",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "execution_mode": execution_mode,
        "stages": {},
    }
    _atomic_json(run_dir / "training_result.json", manifest)
    try:
        if parallel:
            manifest["stages"] = _run_parallel(stages, run_dir)
        else:
            for name, options in stages.items():
                if stage_runner is None:
                    manifest["stages"].update(_run_parallel({name: options}, run_dir))
                else:
                    manifest["stages"][name] = run_stage(
                        name, options, run_dir / f"{name}_adapt.log", stage_runner
                    )
                _atomic_json(run_dir / "training_result.json", manifest)
                _cleanup_cuda()
        manifest["status"] = "completed"
        _atomic_json(run_dir / "training_result.json", manifest)
        _atomic_json(output_dir / "latest_run.json", manifest)
        return manifest
    except BaseException as error:
        manifest["status"] = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        )
        manifest["error"] = f"{type(error).__name__}: {error}"
        _atomic_json(run_dir / "training_result.json", manifest)
        raise


def resolve_checkpoint(stage, explicit_path=None, training_result=None, save_dir=None):
    """Resolve an explicit or terminal checkpoint from a completed run."""
    if stage not in STAGE_NAMES:
        raise ValueError(f"Unknown stage: {stage}")
    chosen = explicit_path
    if chosen is None and training_result is not None:
        if training_result.get("status") != "completed":
            raise RuntimeError("Cannot align using an incomplete training run")
        record = training_result["stages"][stage]
        chosen = record.get("last_path")
        if chosen is None:
            raise ValueError(f"The {stage} training record has no terminal checkpoint")
    if chosen is None and save_dir is not None:
        latest = Path(save_dir) / "latest_run.json"
        if latest.is_file():
            latest_result = json.loads(latest.read_text())
            return resolve_checkpoint(stage, training_result=latest_result)
        directory = Path(save_dir) / f"{stage}_model"
        terminal = directory / "last.pth"
        if terminal.is_file():
            chosen = terminal
    if chosen is None:
        raise FileNotFoundError(f"No {stage} checkpoint specified or recorded")
    path = Path(chosen).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{stage} checkpoint does not exist: {path}")
    print(f"{stage} checkpoint: {path}", flush=True)
    return str(path)


def resolve_dinov2_path(explicit=None, training_result=None, weight_paths=None):
    """Resolve the frozen backbone recorded for the chosen expert weights.

    A checkpoint's neighboring run configuration takes priority over the latest
    notebook run, so explicitly selecting older expert weights also selects
    their recorded backbone. No server-specific weight location is inferred.
    ``weight_paths`` may be one path, a sequence, or a stage-to-path mapping.
    """

    def existing(path):
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"DINOv2 weight file does not exist: {path}")
        return str(path)

    if explicit is not None:
        return existing(explicit)
    if isinstance(weight_paths, dict):
        entries = list(weight_paths.items())
    elif isinstance(weight_paths, (str, os.PathLike)):
        entries = [(None, weight_paths)]
    else:
        entries = [(None, path) for path in (weight_paths or [])]
    requested = set()
    neighbors = []
    for stage, path in entries:
        path = Path(path).expanduser().resolve()
        inferred_stage = path.parent.name.removesuffix("_model")
        stage = stage if stage in STAGE_NAMES else inferred_stage
        if stage in STAGE_NAMES:
            requested.add(stage)
        if path.parent.name in ("coarse_model", "fine_model"):
            neighbors.append((path.parent.parent / "config.json", {inferred_stage}))

    def candidates_from(config_path, stages):
        if not config_path.is_file():
            return []
        try:
            config = json.loads(config_path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(
                f"Cannot read training configuration {config_path}: {error}"
            ) from error
        stages_config = config.get("stages", {})
        candidates = []
        for stage in stages or STAGE_NAMES:
            candidate = stages_config.get(stage, {}).get("dinov2_path")
            if candidate:
                candidates.append(str(Path(candidate).expanduser().resolve()))
        return candidates

    candidates = []
    for config_path, stages in neighbors:
        candidates.extend(candidates_from(config_path, stages))
    if not candidates and training_result and training_result.get("run_dir"):
        candidates = candidates_from(
            Path(training_result["run_dir"]).expanduser().resolve() / "config.json",
            requested,
        )
    candidates = sorted(set(candidates))
    if len(candidates) > 1:
        raise ValueError(
            "Selected expert checkpoints record different DINOv2 backbones; "
            "resolve each stage separately or pass an explicit dinov2_path. "
            + ", ".join(candidates)
        )
    if not candidates:
        packaged = (
            Path(__file__).resolve().parent
            / "check_points"
            / "dinov2_vitl14_pretrain.pth"
        )
        if packaged.is_file():
            return existing(packaged)
        raise FileNotFoundError(
            "No DINOv2 weight path was supplied or recorded for the selected checkpoints. "
            "Pass dinov2_path explicitly, or use a unified training run containing config.json."
        )
    return existing(candidates[0])


def seed_inference(seed):
    """Reset RNGs for a repeatable pair evaluation without importing the trainer."""
    random.seed(seed)
    import numpy as np
    import cv2
    import torch

    np.random.seed(seed % (2**32))
    cv2.setRNGSeed(seed % (2**31 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, help="JSON file describing both training experts"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paths and print the resolved plan without importing torch",
    )
    parser.add_argument(
        "--expected-source-root",
        help="Fail if a different SpaMOMA checkout was imported",
    )
    parser.add_argument("--stage-config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--stage-result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    assert_source_root(args.expected_source_root)
    if args.stage_config:
        stage = json.loads(args.stage_config.read_text())
        result = run_stage(stage["name"], stage["options"])
        if not isinstance(result, dict) or not result.get("last_path"):
            raise RuntimeError("Stage completed without a terminal checkpoint")
        if args.stage_result is None:
            parser.error("--stage-result is required with --stage-config")
        _atomic_json(args.stage_result, result)
        return result
    if args.config is None:
        parser.error("--config is required")
    config = normalize_training_config(json.loads(args.config.read_text()))
    if args.expected_source_root:
        config["expected_source_root"] = args.expected_source_root
    assert_source_root(config.get("expected_source_root"))
    for name, options in config["stages"].items():
        _validate_stage(name, options)
    if args.dry_run:
        config["execution_mode"] = _execution_mode(config)
        print(json.dumps(config, indent=2, ensure_ascii=False))
        return config
    result = run_training(config)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    main()
