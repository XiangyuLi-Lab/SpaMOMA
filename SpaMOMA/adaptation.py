"""Reproducible coarse/fine adaptation with fixed validation and explicit artifacts.

Validation uses held-out synthetic transforms. Its EPE measures geometric
self-supervision, not independent cross-modality slice-registration accuracy.
"""

from contextlib import contextmanager
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import warnings

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler, Subset
import torchvision.transforms as T

from .geometry import correspondence_grid, spatial_affine, warp_pil
from .utils.training_losses import RobustLosses
from .utils.lr_schedule import (
    normalize_lr_floor_schedule,
    lr_multiplier,
    refresh_current_lr,
)
from .signed_palette import (
    AUGMENTATION_CONFIG as SIGNED_PALETTE_CONFIG,
    apply_signed_palette,
    validate_enabled,
)
from .independent_viewports import (
    AUGMENTATION_CONFIG as VIEWPORT_CONFIG,
    validate_enabled as validate_viewports,
    canonical_support,
    make_viewports,
)


@contextmanager
def preserved_rng():
    state = capture_rng()
    try:
        yield
    finally:
        restore_rng(state)


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def seed_everything(seed, deterministic=True, strict_reproducibility=False):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    # Archived runs used warn-only mode. Strict runs reject unsupported kernels.
    torch.use_deterministic_algorithms(
        deterministic, warn_only=not strict_reproducibility
    )


class AugmentedWarpDataset(Dataset):
    def __init__(
        self,
        img_paths,
        epoch_angle_config,
        angle_jitter=5.0,
        flip_prob=0.3,
        use_color_aug=True,
        colorjitter_params=None,
        use_channel_shuffle=False,
        resize=(560, 560),
        normalize_params=None,
        transform=None,
        seed=42,
        cache_images=True,
        mask_background=False,
        foreground_white_threshold=0.97,
        foreground_black_threshold=0.03,
        background_min_variance=1e-4,
        support_signed_palette=False,
        independent_viewports=None,
        white_augmentation_padding=False,
        clean_teacher=False,
        reverse_views=False,
    ):
        if type(white_augmentation_padding) is not bool:
            raise ValueError("white_augmentation_padding must be a boolean")
        if white_augmentation_padding and transform is not None:
            raise ValueError(
                "White augmentation padding requires the deterministic resize and normalization"
            )
        self.clean_teacher = clean_teacher
        self.reverse_views = reverse_views
        self.white_augmentation_padding = white_augmentation_padding
        if white_augmentation_padding:
            self._white_exterior_cache = {}
        self.independent_viewports = validate_viewports(independent_viewports)
        if self.independent_viewports:
            if transform is not None:
                raise ValueError(
                    "Known view geometry requires the default Resize/ToTensor/Normalize transform"
                )
            self._viewport_supports = {}
        self.support_signed_palette = validate_enabled(support_signed_palette)
        self.img_paths = [str(Path(p).expanduser().resolve()) for p in img_paths]
        if not self.img_paths:
            raise ValueError("At least one training image is required")
        for path in self.img_paths:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        self.epoch_angle_config = normalize_angle_config(epoch_angle_config)
        self.angle_jitter, self.flip_prob = float(angle_jitter), float(flip_prob)
        self.use_color_aug, self.use_channel_shuffle = (
            use_color_aug,
            use_channel_shuffle,
        )
        self.seed, self.current_epoch = int(seed), 0
        self.resize = tuple(resize)
        self.H, self.W = self.resize
        params = normalize_params or {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        }
        self.normalize_params = params
        self.mask_background = bool(mask_background)
        self.foreground_white_threshold = float(foreground_white_threshold)
        self.foreground_black_threshold = float(foreground_black_threshold)
        self.background_min_variance = float(background_min_variance)
        if self.background_min_variance < 0:
            raise ValueError("background_min_variance must be non-negative")
        if (
            not 0
            <= self.foreground_black_threshold
            < self.foreground_white_threshold
            <= 1
        ):
            raise ValueError(
                "Require 0 <= foreground_black_threshold < foreground_white_threshold <= 1"
            )
        self.transform = transform or T.Compose(
            [T.Resize(self.resize), T.ToTensor(), T.Normalize(**params)]
        )
        self.colorjitter = (
            T.ColorJitter(
                **(
                    colorjitter_params
                    or {
                        "brightness": (0.5, 1.5),
                        "contrast": (0.5, 1.5),
                        "saturation": (0.5, 1.15),
                        "hue": (-0.1, 0.1),
                    }
                )
            )
            if use_color_aug
            else None
        )
        self._images = {}
        if cache_images:
            for path in self.img_paths:
                with Image.open(path) as image:
                    self._images[path] = image.convert("RGB").copy()
        self.set_current_epoch(0)

    def _angles_for_epoch(self, epoch):
        # Continue the most recent angle stage until the next stage starts.
        eligible = [
            (start, angles)
            for (start, end), angles in self.epoch_angle_config.items()
            if start <= epoch
        ]
        return (
            max(eligible, key=lambda item: item[0])[1]
            if eligible
            else next(iter(self.epoch_angle_config.values()))
        )

    def set_current_epoch(self, epoch):
        self.current_epoch = int(epoch)
        self.current_base_angles = self._angles_for_epoch(self.current_epoch)
        self.current_num_base_angles = len(self.current_base_angles)

    def __len__(self):
        return epoch_size(self, self.current_epoch)

    def _get_aug_params(self, base_angle, rng=None):
        rng = rng or random
        angle = base_angle + rng.uniform(-self.angle_jitter, self.angle_jitter)
        spatial = {
            "angle": angle,
            "flip_h": rng.random() < self.flip_prob,
            "flip_v": rng.random() < self.flip_prob * 0.5,
        }
        ops = []
        if self.use_color_aug:
            if rng.random() < 0.5:
                ops.append("colorjitter")
            if self.use_channel_shuffle and rng.random() < 0.4:
                ops.append("channel_shuffle")
        return spatial, {"type": "+".join(ops) or "none"}, f"angle={angle:.6f}"

    def _apply_color_aug(self, image, params, rng=None):
        rng = rng or random
        if "channel_shuffle" in params["type"]:
            channels = list(image.split())
            rng.shuffle(channels)
            image = Image.merge("RGB", channels)
        if "colorjitter" in params["type"] and self.colorjitter is not None:
            image = self.colorjitter(image)
        return image

    def _training_canvas(self, image, path, matrix, size):
        if not self.white_augmentation_padding:
            return warp_pil(image, matrix, size), None
        from .white_padding import WhiteCanvas, original_exterior

        if path not in self._white_exterior_cache:
            self._white_exterior_cache[path] = original_exterior(image)
        canvas = WhiteCanvas(image, self._white_exterior_cache[path], matrix, size)
        return canvas.photometric_input(), canvas

    def _model_input(self, augmented, box, canvas, name):
        if canvas is None:
            return (
                self.transform(augmented.crop(box) if box is not None else augmented),
                {},
            )
        tensor, mask, geometric, exterior, mixed = canvas.finish(
            augmented, box, self.resize, self.transform, self.normalize_params
        )
        return tensor, {
            f"padding_{name}_mask": mask,
            f"padding_{name}_geometry_mask": geometric,
            f"padding_{name}_exterior_mask": exterior,
            f"padding_{name}_mixed_exterior_mask": mixed,
            f"padding_{name}_fraction": float(mask.float().mean()),
            f"padding_{name}_geometry_fraction": float(geometric.float().mean()),
            f"padding_{name}_exterior_fraction": float(exterior.float().mean()),
        }

    def __getitem__(self, index):
        epoch, index = (
            index if isinstance(index, tuple) else (self.current_epoch, index)
        )
        angles = self._angles_for_epoch(epoch)
        img_idx, angle_idx = divmod(int(index), len(angles))
        path, angle = self.img_paths[img_idx], angles[angle_idx]
        sample_seed = self.seed + int(epoch) * 1_000_003 + int(index) * 97
        rng = random.Random(sample_seed)
        # ColorJitter draws from the CPU Torch RNG; leave the trainer RNG intact.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(sample_seed)
            if path in self._images:
                image = self._images[path].copy()
            else:
                with Image.open(path) as source:
                    image = source.convert("RGB")
            spatial, color, flag = self._get_aug_params(angle, rng)
            matrix, size = spatial_affine(image.size, **spatial)
            photometric_image, white_canvas = self._training_canvas(
                image, path, matrix, size
            )
            augmented = self._apply_color_aug(photometric_image, color, rng)
            palette = None
            if self.support_signed_palette:
                augmented, palette = apply_signed_palette(augmented, sample_seed)
            viewport = None
            if self.independent_viewports:
                if path not in self._viewport_supports:
                    canonical = self.transform(image)
                    fg = (
                        foreground_mask(
                            canonical,
                            self.normalize_params,
                            self.foreground_white_threshold,
                            self.foreground_black_threshold,
                            self.background_min_variance,
                        )
                        if self.mask_background
                        else torch.ones(self.resize)
                    )
                    self._viewport_supports[path] = canonical_support(fg, image.size)
                box_A, box_B, gt, valid, viewport = make_viewports(
                    image.size,
                    size,
                    matrix,
                    self.resize,
                    self._viewport_supports[path],
                    sample_seed,
                )
                im_A = self.transform(image.crop(box_A))
                im_B, padding = self._model_input(augmented, box_B, white_canvas, "A2")
                if not torch.any(valid > 0):
                    raise ValueError(
                        f"No foreground valid correspondences after viewport/full fallback for {path}"
                    )
            else:
                gt, valid = correspondence_grid(image.size, size, self.resize, matrix)
                im_A = self.transform(image)
                im_B, padding = self._model_input(augmented, None, white_canvas, "A2")
                valid = torch.from_numpy(valid)
                if self.mask_background:
                    fg = foreground_mask(
                        im_A,
                        self.normalize_params,
                        self.foreground_white_threshold,
                        self.foreground_black_threshold,
                        self.background_min_variance,
                    )
                    valid = valid * fg
                    if not torch.any(valid > 0):
                        raise ValueError(
                            f"No foreground valid correspondences for {path}; check foreground thresholds"
                        )
            sample = {
                "im_A": im_A,
                "im_B": im_B,
                "gt_correspondence": torch.from_numpy(gt),
                "gt_valid_mask": valid,
                "img_path": path,
                "img_idx": img_idx,
                "flag": flag,
                "sample_epoch": int(epoch),
                "base_angle": angle,
                "final_angle": spatial["angle"],
                "flip_h": spatial["flip_h"],
                "flip_v": spatial["flip_v"],
                "color_aug_type": color["type"],
            }
            sample.update(padding)
            if self.clean_teacher:
                # Same render, viewport, and known coordinates as the augmented support.
                sample["im_support_clean"], _ = self._model_input(
                    photometric_image,
                    box_B if viewport is not None else None,
                    white_canvas,
                    "clean",
                )
            if viewport is not None:
                sample.update(viewport)
            if palette is not None:
                sample.update(
                    support_signed_palette=True,
                    signed_palette_index=palette["index"],
                    signed_palette_permutation=torch.tensor(
                        palette["permutation"], dtype=torch.int64
                    ),
                    signed_palette_complements=torch.tensor(
                        palette["complements"], dtype=torch.bool
                    ),
                )
            if self.reverse_views and self.independent_viewports:
                from .reverse_views import reverse_sample

                sample = reverse_sample(sample, sample_seed, self.resize)
            return sample


def foreground_mask(
    normalized_image,
    normalize_params=None,
    white_threshold=0.97,
    black_threshold=0.03,
    background_min_variance=1e-4,
):
    """Mask background using RGB bounds and optional 11x11 gray variance.

    Normalization is undone before thresholding. Padding does not introduce
    artificial texture along the image boundary.
    """
    params = normalize_params or {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    mean = normalized_image.new_tensor(params["mean"])[:, None, None]
    std = normalized_image.new_tensor(params["std"])[:, None, None]
    rgb = normalized_image * std + mean
    valid = (rgb.amin(dim=0) < white_threshold) & (rgb.amax(dim=0) > black_threshold)
    if background_min_variance > 0:
        gray = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[:, None, None]).sum(0)[
            None, None
        ]
        local_mean = F.avg_pool2d(
            gray, 11, stride=1, padding=5, count_include_pad=False
        )
        local_square = F.avg_pool2d(
            gray.square(), 11, stride=1, padding=5, count_include_pad=False
        )
        variance = (local_square - local_mean.square()).clamp_min(0)[0, 0]
        valid = valid & (variance >= background_min_variance)
    return valid.float()


def normalize_angle_config(config):
    if config is None:
        return {(0, 2**31 - 1): [0.0]}
    if isinstance(config, list):
        config = {(int(s["start"]), int(s["end"])): s["angles"] for s in config}
    result = {}
    for (start, end), angles in sorted(config.items()):
        if not angles or start < 0 or end < start:
            raise ValueError("Invalid epoch-angle curriculum")
        result[(int(start), int(end))] = [float(a) for a in angles]
    if not result:
        raise ValueError("An empty epoch-angle curriculum is invalid")
    return result


def epoch_size(dataset, epoch):
    slots = len(dataset.img_paths)
    return slots * len(dataset._angles_for_epoch(epoch))


class EpochBatchSampler(Sampler):
    """Deterministic batches across epochs, including future-epoch prefetch.

    Each batch contains one epoch only. Restoring at (epoch, batch) skips
    already consumed tasks in the sampler, without replaying augmentation.
    """

    def __init__(
        self, dataset, batch_size, seed, end_epoch, start_epoch=0, start_batch=0
    ):
        self.dataset, self.batch_size, self.seed = dataset, int(batch_size), int(seed)
        self.end_epoch, self.start_epoch, self.start_batch = (
            int(end_epoch),
            int(start_epoch),
            int(start_batch),
        )
        if self.batch_size <= 0 or self.start_epoch < 0 or self.start_batch < 0:
            raise ValueError("Invalid continuous batch sampler bounds")

    def batches_in_epoch(self, epoch):
        count = epoch_size(self.dataset, epoch)
        return (count + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for epoch in range(self.start_epoch, self.end_epoch):
            count = epoch_size(self.dataset, epoch)
            generator = torch.Generator().manual_seed(self.seed + epoch)
            indices = torch.randperm(count, generator=generator).tolist()
            first = self.start_batch if epoch == self.start_epoch else 0
            for batch in range(first, self.batches_in_epoch(epoch)):
                yield [
                    (epoch, index)
                    for index in indices[
                        batch * self.batch_size : (batch + 1) * self.batch_size
                    ]
                ]

    def __len__(self):
        return max(
            0,
            sum(
                self.batches_in_epoch(epoch)
                for epoch in range(self.start_epoch, self.end_epoch)
            )
            - self.start_batch,
        )


def _dino_modules(model):
    """Include upstream's unregistered, one-element DINO list."""
    dino = getattr(getattr(model, "encoder", None), "dinov2_vitl14", None)
    if isinstance(dino, nn.Module):
        return [dino]
    return [module for module in (dino or []) if isinstance(module, nn.Module)]


def apply_training_policy(
    model, bn_layers_eval=True, freeze_cnn=False, *, grouped_learning_rates=False
):
    model.train()
    cnn = getattr(getattr(model, "encoder", None), "cnn", None)
    if cnn is not None:
        cnn.requires_grad_(not freeze_cnn)
        if freeze_cnn:
            cnn.eval()
    if grouped_learning_rates:
        model.decoder.requires_grad_(True)
    for dino in _dino_modules(model):
        dino.eval().requires_grad_(False)
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.requires_grad_(False)
            if bn_layers_eval:
                module.eval()


def build_optimizer_and_scheduler(
    model,
    learning_rate,
    weight_decay,
    lr_decay_steps,
    lr_decay_gamma,
    min_learning_rate,
    *,
    cnn_lr=None,
    decoder_lr=None,
    lr_floor_schedule=None,
):
    """Construct AdamW parameter groups and the declared learning-rate schedule."""
    grouped = cnn_lr is not None or decoder_lr is not None
    if grouped and (cnn_lr is None or decoder_lr is None):
        raise ValueError("cnn_lr and decoder_lr must be supplied together")
    base_lr = decoder_lr if grouped else learning_rate
    if (
        not math.isfinite(base_lr)
        or base_lr <= 0
        or not math.isfinite(min_learning_rate)
        or not 0 < min_learning_rate <= base_lr
    ):
        raise ValueError(
            "Require finite 0 < min_learning_rate <= decoder/base learning rate"
        )
    if grouped:
        if not math.isfinite(cnn_lr) or cnn_lr <= 0:
            raise ValueError("cnn_lr must be finite and positive")
        cnn = getattr(getattr(model, "encoder", None), "cnn", None)
        decoder = getattr(model, "decoder", None)
        if cnn is None or decoder is None:
            raise ValueError(
                "Grouped learning rates require encoder.cnn and decoder modules"
            )
        cnn_ids = {id(p) for p in cnn.parameters()}
        decoder_ids = {id(p) for p in decoder.parameters()}
        if cnn_ids & decoder_ids:
            raise ValueError("CNN and decoder must not share parameters")
        named_groups = {"cnn": [], "decoder": []}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if id(parameter) in cnn_ids:
                named_groups["cnn"].append((name, parameter))
            elif id(parameter) in decoder_ids:
                named_groups["decoder"].append((name, parameter))
            else:
                raise ValueError(
                    f"Trainable parameter belongs to neither CNN nor decoder: {name}"
                )
        if not named_groups["decoder"]:
            raise ValueError("Decoder has no trainable parameters")
        groups, statistics = [], []
        for name, lr in (("cnn", cnn_lr), ("decoder", decoder_lr)):
            entries = named_groups[name]
            if not entries:  # Explicit freeze_cnn=True remains a supported control.
                continue
            names, parameters = zip(*entries)
            groups.append(
                {
                    "params": list(parameters),
                    "lr": lr,
                    "name": name,
                    "param_names": list(names),
                }
            )
            statistics.append(
                {
                    "name": name,
                    "parameter_tensors": len(parameters),
                    "parameter_numel": sum(p.numel() for p in parameters),
                    "parameter_names": list(names),
                    "initial_lr": lr,
                    "min_lr": lr * min_learning_rate / decoder_lr,
                }
            )
        optimizer = torch.optim.AdamW(groups, lr=decoder_lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        statistics = None
    schedule = normalize_lr_floor_schedule(lr_floor_schedule, min_learning_rate)
    if schedule is None:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: max(
                min_learning_rate / base_lr, lr_decay_gamma ** (step // lr_decay_steps)
            ),
        )
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: lr_multiplier(
                step,
                base_lr,
                min_learning_rate,
                lr_decay_steps,
                lr_decay_gamma,
                schedule,
            ),
        )
    return optimizer, scheduler, statistics


def _tensor_state_hash(entries):
    digest = hashlib.sha256()
    count, numel = 0, 0
    for name, value in sorted(entries, key=lambda item: item[0]):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        count, numel = count + 1, numel + tensor.numel()
    return {"sha256": digest.hexdigest(), "tensors": count, "numel": numel}


def training_freeze_snapshot(model):
    """Read-only proof, including DINO state absent from model.state_dict()."""
    bn_state, bn_ids = [], set()
    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if module.training or any(p.requires_grad for p in module.parameters()):
                raise RuntimeError(f"BN must remain frozen and eval: {name}")
            bn_state.extend(
                (f"{name}.{key}", value) for key, value in module.state_dict().items()
            )
            bn_ids.update(id(p) for p in module.parameters())
    dino_state = []
    for index, dino in enumerate(_dino_modules(model)):
        if dino.training or any(p.requires_grad for p in dino.parameters()):
            raise RuntimeError("DINO must remain frozen and eval")
        dino_state.extend(
            (f"dino{index}.{key}", value) for key, value in dino.state_dict().items()
        )
    cnn = getattr(getattr(model, "encoder", None), "cnn", None)
    cnn_state = (
        []
        if cnn is None
        else [
            (name, value)
            for name, value in cnn.named_parameters()
            if id(value) not in bn_ids
        ]
    )
    return {
        "bn": _tensor_state_hash(bn_state),
        "dino": _tensor_state_hash(dino_state),
        "cnn_non_bn": _tensor_state_hash(cnn_state),
    }


def compare_freeze_snapshot(initial, current, *, require_cnn_update=False):
    evidence = {
        "snapshot": current,
        "bn_unchanged": current["bn"] == initial["bn"],
        "dino_unchanged": current["dino"] == initial["dino"],
        "cnn_updated": current["cnn_non_bn"] != initial["cnn_non_bn"],
    }
    if not evidence["bn_unchanged"] or not evidence["dino_unchanged"]:
        raise RuntimeError("Frozen BN/DINO state changed during training")
    if require_cnn_update and not evidence["cnn_updated"]:
        raise RuntimeError(
            "CNN parameters did not update despite successful optimizer steps"
        )
    return evidence


def optimizer_update(model, optimizer, scaler, scheduler, gradient_clip=1.0):
    """Return (gradient norm, did_update); FP16 overflow remains recoverable.

    GradScaler records non-finite gradients during unscale_ and skips the
    corresponding optimizer step. Its backoff after update() identifies that
    skip, while a stable/growing scale identifies a real update. Disabled AMP
    retains the original strict clipping and optimizer/scheduler ordering.
    """
    scaled = scaler.is_enabled()
    before_scale = scaler.get_scale() if scaled else None
    if scaled and before_scale <= 0:
        raise FloatingPointError(
            "GradScaler scale is non-positive; FP16 cannot recover"
        )
    scaler.unscale_(optimizer)
    if gradient_clip is not None:
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip, error_if_nonfinite=not scaled
        )
    else:
        norm = next(model.parameters()).new_zeros(())
    # On an overflow, clipping may leave non-finite discarded gradients, but
    # unscale_ has already recorded found_inf and scaler.step will skip them.
    scaler.step(optimizer)
    scaler.update()
    did_update = not scaled or scaler.get_scale() >= before_scale
    if did_update and scheduler is not None:
        scheduler.step()
    return norm, did_update


def _atomic_save(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_link(source, path):
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        temporary.unlink(missing_ok=True)
        try:
            os.link(source, temporary)
        except OSError as error:
            if error.errno not in {
                errno.EPERM,
                errno.EACCES,
                errno.EXDEV,
                errno.EMLINK,
                errno.ENOSYS,
                errno.EOPNOTSUPP,
            }:
                raise
            shutil.copyfile(source, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class _FixedValidationBatches:
    """Reuse fixed-seed CPU inputs while recomputing all model predictions."""

    def __init__(self, loader):
        self.loader = loader
        self.batches = None

    def __iter__(self):
        if self.batches is not None:
            yield from self.batches
            return
        pending = []
        size = 0
        for batch in self.loader:
            size += sum(
                v.numel() * v.element_size()
                for v in batch.values()
                if torch.is_tensor(v)
            )
            if size <= 512 * 1024**2:
                pending.append(batch)
            else:
                pending.clear()
            yield batch
        if size <= 512 * 1024**2:
            self.batches = pending


def _atomic_json(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    os.replace(temporary, path)


def _to_device(batch, device):
    result = {
        key: (
            value.to(device, non_blocking=device.type == "cuda")
            if torch.is_tensor(value)
            else value
        )
        for key, value in batch.items()
    }
    if "img_path" in batch:
        enabled = batch.get("independent_viewports", False)
        disable_cache = (
            bool(enabled.any()) if torch.is_tensor(enabled) else bool(enabled)
        )
        if not disable_cache:
            result["dino_cache_keys"] = batch["img_path"]
        else:
            result.pop("dino_cache_keys", None)
    return result


def _validation_metrics(model, loader, device):
    sums = torch.zeros(5, dtype=torch.float64, device=device)
    padding_total, padding_n = 0, 0
    with preserved_rng(), torch.inference_mode():
        model.eval()
        for batch in loader:
            batch = _to_device(batch, device)
            if "padding_A2_fraction" in batch:
                padding_total = padding_total + batch["padding_A2_fraction"].sum()
                padding_n += len(batch["padding_A2_fraction"])
            outputs = model(batch)
            flow = outputs[min(outputs)]["flow"].float()
            target = batch["gt_correspondence"].float()
            height, width = target.shape[1:3]
            target = 2 * (target + 0.5) / target.new_tensor([width, height]) - 1
            target = F.interpolate(
                target.permute(0, 3, 1, 2),
                size=flow.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            valid = (
                F.interpolate(
                    batch["gt_valid_mask"][:, None],
                    size=flow.shape[-2:],
                    mode="nearest",
                )[:, 0]
                > 0.99
            )
            error = (
                (flow - target)
                * flow.new_tensor([width / 2, height / 2])[None, :, None, None]
            ).norm(dim=1)
            sums[0] += error[valid].double().sum()
            sums[1] += (error[valid] <= 1).double().sum()
            sums[2] += (error[valid] <= 3).double().sum()
            sums[3] += valid.sum()
            sums[4] += valid.numel()
    epe, pck1, pck3, count, total = sums.cpu().tolist()
    if not count:
        raise RuntimeError("Validation contains no valid correspondences")
    result = {
        "epe_px": epe / count,
        "pck_1px": pck1 / count,
        "pck_3px": pck3 / count,
        "valid_fraction": count / total,
        "metric_scope": "held_out_synthetic_transforms",
    }
    if padding_n:
        result.update(
            white_augmentation_padding=True,
            padding_A2_fraction=float(padding_total.cpu()) / padding_n,
        )
    return result


def _resolve_precision(model, device, amp_dtype):
    choices = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if amp_dtype not in choices:
        raise ValueError(f"Unknown amp_dtype: {amp_dtype}")
    dtype = choices[amp_dtype]
    if device.type != "cuda" or (
        dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported()
    ):
        dtype = torch.float32
    for module in model.modules():
        if hasattr(module, "amp_dtype"):
            module.amp_dtype = dtype
        if hasattr(module, "amp"):
            module.amp = dtype != torch.float32
    # DINO is deliberately held in a list in upstream RoMa, outside modules().
    encoder = getattr(model, "encoder", None)
    if hasattr(encoder, "dinov2_vitl14"):
        encoder.dinov2_vitl14[0].to(device=device, dtype=dtype).eval().requires_grad_(
            False
        )
    return dtype


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(path):
    if path is None:
        return None
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def run_adaptation(
    img_paths,
    epochs=1000,
    batch_size=4,
    checkpoint_save_step=None,
    checkpoint_dir=None,
    epoch_angle_config=None,
    angle_jitter=10,
    flip_prob=0.5,
    use_color_aug=True,
    use_channel_shuffle=True,
    bn_layers_eval=True,
    gpu_id=0,
    log_flag=None,
    *,
    pretrained_path=None,
    dinov2_path=None,
    device=None,
    seed=42,
    learning_rate=1e-4,
    weight_decay=0.01,
    freeze_cnn=None,
    cnn_lr=None,
    decoder_lr=None,
    num_workers=0,
    validation_every=25,
    validation_samples=8,
    validation_seed=1042,
    patience=None,
    min_epochs=0,
    resume_path=None,
    amp_dtype="bf16",
    gradient_clip=1.0,
    max_steps=None,
    cache_images=True,
    lr_decay_steps=2000,
    lr_decay_gamma=0.5,
    min_learning_rate=1e-6,
    lr_floor_schedule=None,
    deterministic=True,
    strict_reproducibility=False,
    resize=(560, 560),
    model_factory=None,
    cache_dino_features=True,
    validation_angles=None,
    mask_background=False,
    foreground_white_threshold=0.97,
    foreground_black_threshold=0.03,
    validation_img_paths=None,
    preservation_validation=False,
    preservation_tolerance_px=0.25,
    background_min_variance=1e-4,
    regional_weight=0.0,
    quality_weight=0.0,
    spread_weight=0.0,
    support_signed_palette=False,
    independent_viewports=None,
    white_augmentation_padding=False,
    clean_teacher_weight=0.0,
):
    """Train one independent expert and return explicit artifact paths.

    `best.pth` and `last.pth` are inference-compatible state_dicts. `resume.pt`
    also contains optimizer/scheduler/scaler/RNG and the exact data position.
    Epoch/step schedules are independent of the requested final epoch count.
    Supplying both cnn_lr and decoder_lr enables separate optimizer groups.
    min_learning_rate is the decoder floor; CNN uses the same decay multiplier.
    """
    if (
        not 0 <= clean_teacher_weight <= 1
        or clean_teacher_weight
        and (log_flag != "coarse" or not white_augmentation_padding)
    ):
        raise ValueError(
            "clean teacher requires direct coarse training with white support padding"
        )
    if not 0 <= spread_weight <= 1 or (spread_weight and log_flag != "coarse"):
        raise ValueError("spread_weight must be in [0, 1] and used only for coarse")
    if not 0 <= quality_weight <= 1:
        raise ValueError("quality_weight must be in [0, 1]")
    if not 0 <= regional_weight <= 1 or (regional_weight and log_flag != "coarse"):
        raise ValueError("regional_weight must be in [0, 1] and used only for coarse")
    if type(white_augmentation_padding) is not bool:
        raise ValueError("white_augmentation_padding must be a boolean")
    independent_viewports = validate_viewports(independent_viewports)
    support_signed_palette = validate_enabled(support_signed_palette)
    if freeze_cnn is not None and not isinstance(freeze_cnn, bool):
        raise ValueError("freeze_cnn must be a boolean")
    freeze_cnn = bool(freeze_cnn)
    grouped_learning_rates = cnn_lr is not None or decoder_lr is not None
    if grouped_learning_rates:
        if cnn_lr is None or decoder_lr is None:
            raise ValueError("cnn_lr and decoder_lr must be supplied together")
        if not bn_layers_eval:
            raise ValueError(
                "Grouped CNN/decoder training requires bn_layers_eval=True"
            )
        if any(
            not math.isfinite(value) or value <= 0 for value in (cnn_lr, decoder_lr)
        ):
            raise ValueError("cnn_lr and decoder_lr must be finite and positive")
    if epochs <= 0 or batch_size <= 0 or num_workers < 0:
        raise ValueError(
            "epochs/batch_size must be positive and num_workers non-negative"
        )
    if validation_every <= 0 or validation_samples <= 0 or lr_decay_steps <= 0:
        raise ValueError(
            "validation_every/validation_samples/lr_decay_steps must be positive"
        )
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive")
    schedule_base_lr = decoder_lr if grouped_learning_rates else learning_rate
    if (
        learning_rate <= 0
        or not 0 < min_learning_rate <= schedule_base_lr
        or not 0 < lr_decay_gamma <= 1
    ):
        raise ValueError(
            "Require 0 < min_learning_rate <= learning_rate and 0 < lr_decay_gamma <= 1"
        )
    lr_floor_schedule = normalize_lr_floor_schedule(
        lr_floor_schedule, min_learning_rate
    )
    if checkpoint_save_step is not None and checkpoint_save_step <= 0:
        raise ValueError("checkpoint_save_step must be positive")
    if patience is not None and patience <= 0:
        raise ValueError("patience must be positive")
    if preservation_tolerance_px < 0:
        raise ValueError("preservation_tolerance_px must be non-negative")
    if checkpoint_dir is None:
        raise ValueError("checkpoint_dir is required")
    root = Path(checkpoint_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    history_path, best_path = root / "history.jsonl", root / "best.pth"
    last_path, resume_output = root / "last.pth", root / "resume.pt"
    if not resume_path and (
        history_path.exists() or best_path.exists() or last_path.exists()
    ):
        raise FileExistsError(
            f"Training output already exists in {root}; use a new run directory or resume_path"
        )
    device = torch.device(device if device is not None else f"cuda:{gpu_id}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run on a GPU node, or explicitly pass device='cpu' for tests."
        )
    if device.type == "cuda":
        device = torch.device(
            "cuda",
            device.index if device.index is not None else torch.cuda.current_device(),
        )
        torch.cuda.set_device(device)
    if strict_reproducibility and not deterministic:
        raise ValueError("strict_reproducibility requires deterministic=True")
    if (
        strict_reproducibility
        and device.type == "cuda"
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        not in (":4096:8", ":16:8")
    ):
        raise ValueError(
            "Strict CUDA training requires a deterministic cuBLAS workspace"
        )
    seed_everything(int(seed), deterministic, strict_reproducibility)
    dataset = AugmentedWarpDataset(
        img_paths,
        epoch_angle_config,
        angle_jitter,
        flip_prob,
        use_color_aug,
        use_channel_shuffle=use_channel_shuffle,
        resize=resize,
        seed=seed,
        cache_images=cache_images,
        mask_background=mask_background,
        foreground_white_threshold=foreground_white_threshold,
        foreground_black_threshold=foreground_black_threshold,
        background_min_variance=background_min_variance,
        support_signed_palette=support_signed_palette,
        independent_viewports=independent_viewports,
        white_augmentation_padding=white_augmentation_padding,
        clean_teacher=bool(clean_teacher_weight),
        reverse_views=(log_flag == "fine"),
    )
    if validation_angles is None:
        validation_angles = (
            [0] if log_flag == "fine" else [0, 45, 90, 135, 180, 225, 270, 315]
        )
    validation_angles = [float(angle) for angle in validation_angles]
    if not validation_angles or not all(
        math.isfinite(angle) for angle in validation_angles
    ):
        raise ValueError("validation_angles must contain finite angles")
    validation_paths = [
        str(Path(path).expanduser().resolve())
        for path in (
            validation_img_paths
            if validation_img_paths is not None
            else dataset.img_paths
        )
    ]
    if not validation_paths:
        raise ValueError("validation_img_paths must contain at least one image")
    if cache_images:
        for path in validation_paths:
            if path not in dataset._images:
                with Image.open(path) as image:
                    dataset._images[path] = image.convert("RGB").copy()

    def validation_loader(angles, clean=False):
        repetitions = max(
            1, math.ceil(validation_samples / (len(validation_paths) * len(angles)))
        )
        validation = AugmentedWarpDataset(
            validation_paths,
            {(0, 2**31 - 1): angles * repetitions},
            angle_jitter=0 if clean else angle_jitter,
            flip_prob=0 if clean else flip_prob,
            use_color_aug=False if clean else use_color_aug,
            use_channel_shuffle=False if clean else use_channel_shuffle,
            resize=resize,
            seed=validation_seed,
            cache_images=False,
            mask_background=True if clean else mask_background,
            foreground_white_threshold=foreground_white_threshold,
            foreground_black_threshold=foreground_black_threshold,
            background_min_variance=background_min_variance,
            support_signed_palette=False,
            independent_viewports=None,
            white_augmentation_padding=white_augmentation_padding,
        )
        validation._images = dataset._images
        indices = torch.randperm(
            len(validation), generator=torch.Generator().manual_seed(validation_seed)
        )[:validation_samples].tolist()
        loader = DataLoader(
            Subset(validation, indices),
            batch_size=batch_size,
            num_workers=0,
            generator=torch.Generator().manual_seed(validation_seed),
            pin_memory=device.type == "cuda",
        )
        return _FixedValidationBatches(loader), indices

    val_loader, validation_indices = validation_loader(validation_angles)
    preservation_angles = (
        [3.0, -3.0] if log_flag == "fine" else [22.5 + 45 * index for index in range(8)]
    )
    preservation_loader, preservation_indices = (
        validation_loader(preservation_angles, clean=True)
        if preservation_validation
        else (None, [])
    )
    batch_sampler = EpochBatchSampler(dataset, batch_size, seed, end_epoch=epochs)
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=device.type == "cuda",
    )
    base_dir = Path(__file__).resolve().parent / "check_points"
    if model_factory is None:
        from .utils.train_roma_outdoor import get_model

        model_factory = get_model
        pretrained_path = (
            Path(pretrained_path) if pretrained_path else base_dir / "roma_outdoor.pth"
        )
        dinov2_path = (
            Path(dinov2_path)
            if dinov2_path
            else base_dir / "dinov2_vitl14_pretrain.pth"
        )
        if not Path(pretrained_path).is_file() or not Path(dinov2_path).is_file():
            raise FileNotFoundError(
                "Explicit local RoMa and DINOv2 pretrained weights are required"
            )
    dino_weights = (
        torch.load(dinov2_path, map_location="cpu", weights_only=True)
        if dinov2_path
        else None
    )
    model = model_factory(pretrained_backbone=False, dinov2_weights=dino_weights)
    del dino_weights
    if pretrained_path:
        initial_state = torch.load(
            pretrained_path, map_location="cpu", weights_only=True
        )
        model.load_state_dict(initial_state, strict=True)
        del initial_state
    if strict_reproducibility:
        from .deterministic_sampling import configure_refiners

        configure_refiners(model)
    model.to(device)
    precision = _resolve_precision(model, device, amp_dtype)
    if hasattr(model, "encoder"):
        model.encoder.cache_dino_features = bool(cache_dino_features)
    apply_training_policy(
        model, bn_layers_eval, freeze_cnn, grouped_learning_rates=grouped_learning_rates
    )
    optimizer, scheduler, optimizer_groups = build_optimizer_and_scheduler(
        model,
        learning_rate,
        weight_decay,
        lr_decay_steps,
        lr_decay_gamma,
        min_learning_rate,
        cnn_lr=cnn_lr,
        decoder_lr=decoder_lr,
        lr_floor_schedule=lr_floor_schedule,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and precision == torch.float16
    )
    loss_fn = RobustLosses(
        ce_weight=0.01,
        local_dist={1: 4, 2: 4, 4: 8, 8: 8},
        local_largest_scale=8,
        alpha=0.5,
        c=1e-4,
        regional_weight=regional_weight,
        quality_weight=quality_weight,
        spread_weight=spread_weight,
    )
    global_step, start_epoch, skip_batches = 0, 0, 0
    attempted_steps, skipped_updates = 0, 0
    best_metric, best_epoch, stale_validations = float("inf"), -1, 0
    previous_config = None
    best_checkpoint_sha256 = None
    baseline_preservation = None
    best_validation_metrics, best_preservation_metrics = None, None
    freeze_audit = None
    if resume_path:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if (
            grouped_learning_rates
            or state.get("config", {}).get("optimizer_groups") is not None
        ):
            if state.get("config", {}).get("optimizer_groups") != optimizer_groups:
                raise ValueError(
                    "Resume optimizer groups/parameter names differ from saved training"
                )
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        global_step, start_epoch, skip_batches = (
            state["global_step"],
            state["next_epoch"],
            state["next_batch"],
        )
        skipped_updates = state.get("skipped_updates", 0)
        attempted_steps = state.get("attempted_steps", global_step + skipped_updates)
        best_metric, best_epoch = state["best_metric"], state["best_epoch"]
        stale_validations = state.get("stale_validations", 0)
        previous_config = state.get("config", {})
        freeze_audit = state.get("freeze_audit")
        if grouped_learning_rates and freeze_audit is None:
            raise ValueError("Grouped resume checkpoint lacks freeze audit")
        baseline_preservation = state.get("baseline_preservation")
        best_validation_metrics = state.get("best_validation_metrics")
        best_preservation_metrics = state.get("best_preservation_metrics")
        if preservation_validation:
            if not isinstance(baseline_preservation, dict) or not math.isfinite(
                baseline_preservation.get("epe_px", float("nan"))
            ):
                raise ValueError(
                    "Resume checkpoint lacks a finite preservation baseline"
                )
            if previous_config.get("baseline_preservation") != baseline_preservation:
                raise ValueError(
                    "Saved preservation baseline disagrees with checkpoint configuration"
                )
            if not isinstance(best_preservation_metrics, dict) or not math.isfinite(
                best_preservation_metrics.get("epe_px", float("nan"))
            ):
                raise ValueError(
                    "Resume checkpoint lacks finite best preservation metrics"
                )
            if (
                best_preservation_metrics["epe_px"]
                > baseline_preservation["epe_px"] + preservation_tolerance_px
            ):
                raise ValueError(
                    "Saved best checkpoint violates its preservation guard"
                )
            if (
                not isinstance(best_validation_metrics, dict)
                or best_validation_metrics.get("epe_px") != best_metric
            ):
                raise ValueError(
                    "Saved best validation metric does not match best_metric"
                )
        best_checkpoint_sha256 = state.get("best_checkpoint_sha256")
        if not best_checkpoint_sha256:
            raise ValueError(
                "Resume checkpoint lacks best_checkpoint_sha256; start a fresh run"
            )
        candidates = [
            Path(
                state.get("best_checkpoint_path", Path(resume_path).parent / "best.pth")
            ),
            Path(resume_path).resolve().parent / "best.pth",
        ]
        previous_best = next(
            (
                candidate
                for candidate in candidates
                if candidate.is_file()
                and _sha256_file(candidate) == best_checkpoint_sha256
            ),
            None,
        )
        if previous_best is None:
            raise FileNotFoundError(
                "Saved best checkpoint is missing or was overwritten; expected SHA256 "
                + best_checkpoint_sha256
                + "; checked: "
                + ", ".join(map(str, candidates))
            )
        if previous_best.resolve() != best_path:
            temporary_best = best_path.with_name(best_path.name + f".tmp.{os.getpid()}")
            shutil.copy2(previous_best, temporary_best)
            os.replace(temporary_best, best_path)
        restore_rng(state["rng"])
        del state
    config = {
        "seed": seed,
        "validation_seed": validation_seed,
        "img_paths": dataset.img_paths,
        "deterministic": deterministic,
        "validation_angles": validation_angles,
        "mask_background": bool(mask_background),
        "foreground_white_threshold": foreground_white_threshold,
        "foreground_black_threshold": foreground_black_threshold,
        "background_min_variance": background_min_variance,
        "validation_img_paths": validation_paths,
        "validation_images": [_file_identity(path) for path in validation_paths],
        "preservation_validation": bool(preservation_validation),
        "preservation_tolerance_px": preservation_tolerance_px,
        "preservation_angles": preservation_angles,
        "preservation_indices": preservation_indices,
        "baseline_preservation": baseline_preservation,
        "epoch_angle_config": [
            {"start": s, "end": e, "angles": a}
            for (s, e), a in dataset.epoch_angle_config.items()
        ],
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "angle_jitter": angle_jitter,
        "flip_prob": flip_prob,
        "use_color_aug": use_color_aug,
        "use_channel_shuffle": use_channel_shuffle,
        "gradient_clip": gradient_clip,
        "lr_decay_steps": lr_decay_steps,
        "lr_decay_gamma": lr_decay_gamma,
        "min_learning_rate": min_learning_rate,
        "cache_dino_features": cache_dino_features,
        "images": [_file_identity(p) for p in dataset.img_paths],
        "weight_decay": weight_decay,
        "bn_layers_eval": bn_layers_eval,
        "freeze_cnn": freeze_cnn,
        "num_workers": num_workers,
        "validation_every": validation_every,
        "validation_samples": validation_samples,
        "validation_indices": validation_indices,
        "amp_dtype": str(precision),
        "device": str(device),
        "max_steps": max_steps,
        "source": str(Path(__file__).resolve()),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pretrained": _file_identity(pretrained_path),
        "dinov2": _file_identity(dinov2_path),
        "resize": list(resize),
        "metric_scope": "held_out_synthetic_transforms",
    }
    if grouped_learning_rates:
        config.update(
            cnn_lr=cnn_lr,
            decoder_lr=decoder_lr,
            optimizer_groups=optimizer_groups,
            min_cnn_learning_rate=cnn_lr * min_learning_rate / decoder_lr,
            learning_rate=decoder_lr,
        )
    if white_augmentation_padding:
        from .white_padding import PADDING_CONFIG as WHITE_PADDING_CONFIG

        config.update(
            white_augmentation_padding=True,
            white_padding_policy=dict(WHITE_PADDING_CONFIG),
        )
    if clean_teacher_weight:
        config["clean_teacher_weight"] = clean_teacher_weight
    if spread_weight:
        config["spread_weight"] = spread_weight
    if quality_weight:
        config["quality_weight"] = quality_weight
    if regional_weight:
        config["regional_weight"] = regional_weight
    if support_signed_palette:
        config.update(
            support_signed_palette=True,
            signed_palette_policy=dict(SIGNED_PALETTE_CONFIG),
        )
    if independent_viewports:
        config.update(
            independent_viewports=True,
            independent_viewports_policy=dict(VIEWPORT_CONFIG),
        )
    if lr_floor_schedule is not None:
        config["lr_floor_schedule"] = lr_floor_schedule
    if strict_reproducibility:
        config["reproducibility_policy"] = "strict_cpu_grid_backward_v1"
    if previous_config is not None:
        unsupported = [
            key
            for key in set(previous_config) - set(config)
            if previous_config[key] not in (None, False, 0)
        ]
        if unsupported:
            raise ValueError(
                "Resume contains settings outside the released trainer: "
                + ", ".join(sorted(unsupported))
            )
        if previous_config.get("reproducibility_policy") != config.get(
            "reproducibility_policy"
        ):
            raise ValueError("Resume must use the original reproducibility policy")
        exact_keys = [
            "seed",
            "validation_seed",
            "img_paths",
            "images",
            "epoch_angle_config",
            "deterministic",
            "validation_angles",
            "mask_background",
            "foreground_white_threshold",
            "foreground_black_threshold",
            "background_min_variance",
            "validation_img_paths",
            "validation_images",
            "preservation_validation",
            "preservation_tolerance_px",
            "preservation_angles",
            "preservation_indices",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "bn_layers_eval",
            "freeze_cnn",
            "dinov2",
            "cache_dino_features",
            "angle_jitter",
            "flip_prob",
            "use_color_aug",
            "use_channel_shuffle",
            "gradient_clip",
            "lr_decay_steps",
            "lr_decay_gamma",
            "min_learning_rate",
            "validation_samples",
            "validation_indices",
            "validation_every",
            "amp_dtype",
            "resize",
        ]
        exact_keys += [
            "clean_teacher_weight",
            "spread_weight",
            "quality_weight",
            "regional_weight",
            "white_augmentation_padding",
            "white_padding_policy",
            "support_signed_palette",
            "signed_palette_policy",
            "independent_viewports",
            "independent_viewports_policy",
        ]
        if grouped_learning_rates:
            exact_keys += [
                "cnn_lr",
                "decoder_lr",
                "optimizer_groups",
                "min_cnn_learning_rate",
            ]

        # Extending only a stage end (e.g. 900 -> 1000 epochs) does not
        # change this dataset: stage starts and angle sets define its schedule.
        def comparable(value, key):
            if key in ("white_augmentation_padding",):
                return False if value is None else value
            if key == "independent_viewports":
                return validate_viewports(value)
            if key == "support_signed_palette":
                return False if value is None else validate_enabled(value)
            if key in (
                "clean_teacher_weight",
                "spread_weight",
                "quality_weight",
                "regional_weight",
            ):
                return 0.0 if value is None else float(value)
            if key == "epoch_angle_config":
                return [(stage["start"], stage["angles"]) for stage in value or []]
            return value

        differences = [
            k
            for k in exact_keys
            if comparable(previous_config.get(k), k) != comparable(config.get(k), k)
        ]
        if differences:
            raise ValueError(
                "Resume configuration differs from saved training: "
                + ", ".join(differences)
            )
        if (
            lr_floor_schedule is not None
            or previous_config.get("lr_floor_schedule") is not None
        ):
            lr_floor_resume_proof = refresh_current_lr(
                optimizer, scheduler, previous_config, config, global_step
            )
            _atomic_json(lr_floor_resume_proof, root / "lr_floor_resume_proof.json")
        if previous_config.get("source_sha256") != config["source_sha256"]:
            warnings.warn(
                "Training source changed since this resume checkpoint was written; verify numerical compatibility.",
                RuntimeWarning,
            )
    if grouped_learning_rates:
        snapshot = training_freeze_snapshot(model)
        if freeze_audit is None:
            freeze_audit = {"initial": snapshot, "first_update": None, "terminal": None}
        else:
            compare_freeze_snapshot(freeze_audit["initial"], snapshot)
        _atomic_json(freeze_audit, root / "freeze_audit.json")
    _atomic_json(config, root / "trainer_config.json")
    batch_sampler.start_epoch, batch_sampler.start_batch = start_epoch, skip_batches
    checkpoint_save_step = checkpoint_save_step or max(1, epochs)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    last_saved_token = None
    print(
        f"[{log_flag}] device={device} precision={precision} images={len(dataset.img_paths)} output={root}",
        flush=True,
    )
    if grouped_learning_rates:
        print(
            f"[{log_flag}] optimizer_groups=" + json.dumps(optimizer_groups), flush=True
        )

    weights_version = None
    weights_path = None

    def save_weights(path):
        nonlocal weights_version, weights_path
        version = (global_step, attempted_steps)
        if weights_version != version:
            _atomic_save(model.state_dict(), path)
        elif path != weights_path:
            _atomic_link(weights_path, path)
        weights_version, weights_path = version, path

    def save_progress(next_epoch, next_batch):
        nonlocal last_saved_token
        token = (
            global_step,
            attempted_steps,
            skipped_updates,
            next_epoch,
            next_batch,
            best_metric,
            stale_validations,
        )
        if token == last_saved_token:
            return
        save_weights(last_path)
        resume_state = {
            "format_version": 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": capture_rng(),
            "global_step": global_step,
            "next_epoch": next_epoch,
            "next_batch": next_batch,
            "attempted_steps": attempted_steps,
            "skipped_updates": skipped_updates,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "baseline_preservation": baseline_preservation,
            "best_validation_metrics": best_validation_metrics,
            "best_preservation_metrics": best_preservation_metrics,
            "stale_validations": stale_validations,
            "config": config,
            "best_checkpoint_path": str(best_path),
            "best_checkpoint_sha256": best_checkpoint_sha256,
        }
        if grouped_learning_rates:
            resume_state["freeze_audit"] = freeze_audit
        _atomic_save(resume_state, resume_output)
        last_saved_token = token

    def validate(epoch):
        nonlocal best_metric, best_epoch, stale_validations, best_checkpoint_sha256
        nonlocal baseline_preservation, best_validation_metrics, best_preservation_metrics
        metrics = _validation_metrics(model, val_loader, device)
        preservation = (
            _validation_metrics(model, preservation_loader, device)
            if preservation_validation
            else None
        )
        if not math.isfinite(metrics["epe_px"]) or (
            preservation is not None and not math.isfinite(preservation["epe_px"])
        ):
            raise FloatingPointError("Non-finite fixed-validation EPE")
        if preservation is not None and baseline_preservation is None:
            baseline_preservation = dict(preservation)
            config["baseline_preservation"] = baseline_preservation
            _atomic_json(config, root / "trainer_config.json")
        eligible = (
            preservation is None
            or preservation["epe_px"]
            <= baseline_preservation["epe_px"] + preservation_tolerance_px
        )
        if metrics["epe_px"] < best_metric and eligible:
            best_metric, best_epoch, stale_validations = metrics["epe_px"], epoch, 0
            best_validation_metrics = dict(metrics)
            best_preservation_metrics = (
                dict(preservation) if preservation is not None else None
            )
            save_weights(best_path)
            best_checkpoint_sha256 = _sha256_file(best_path)
        else:
            stale_validations += 1
        apply_training_policy(
            model,
            bn_layers_eval,
            freeze_cnn,
            grouped_learning_rates=grouped_learning_rates,
        )
        return metrics, preservation, eligible

    with history_path.open("a", buffering=1) as history:
        if not resume_path:
            baseline, preservation, eligible = validate(0)
            history.write(
                json.dumps(
                    {
                        "epoch": 0,
                        "global_step": 0,
                        "validation": baseline,
                        "preservation": preservation,
                        "checkpoint_eligible": eligible,
                        "elapsed_s": time.perf_counter() - started,
                    }
                )
                + "\n"
            )
        next_epoch, next_batch = start_epoch, skip_batches
        stop = max_steps is not None and global_step >= max_steps
        training_iterator = iter(loader) if not stop and start_epoch < epochs else None
        for epoch in range(start_epoch, epochs):
            if stop:
                break
            dataset.set_current_epoch(epoch)
            apply_training_policy(
                model,
                bn_layers_eval,
                freeze_cnn,
                grouped_learning_rates=grouped_learning_rates,
            )
            epoch_started = time.perf_counter()
            total_loss = torch.zeros((), device=device)
            metrics_sum, batch_count, sample_count = {}, 0, 0
            epoch_updates, epoch_skips = 0, 0
            epoch_batch_count = batch_sampler.batches_in_epoch(epoch)
            first_batch = skip_batches if epoch == start_epoch else 0
            for batch_idx in range(first_batch, epoch_batch_count):
                if max_steps is not None and global_step >= max_steps:
                    stop = True
                    break
                batch = _to_device(next(training_iterator), device)
                optimizer.zero_grad(set_to_none=True)
                if clean_teacher_weight:
                    from .clean_teacher import training_loss as distill_clean

                    outputs, query, _ = model(
                        batch, return_global_training_features=True
                    )
                    loss = loss_fn(outputs, batch)
                    auxiliary, diagnostics = distill_clean(model, query, outputs, batch)
                    loss_fn.last_metrics.update(diagnostics)
                    loss = loss + clean_teacher_weight * auxiliary
                else:
                    outputs = model(batch)
                    loss = loss_fn(outputs, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss at epoch={epoch+1}, batch={batch_idx}, step={global_step}"
                    )
                scaler.scale(loss).backward()
                norm, did_update = optimizer_update(
                    model, optimizer, scaler, scheduler, gradient_clip
                )
                attempted_steps += 1
                if did_update:
                    global_step += 1
                    epoch_updates += 1
                    if grouped_learning_rates and freeze_audit["first_update"] is None:
                        freeze_audit["first_update"] = dict(
                            compare_freeze_snapshot(
                                freeze_audit["initial"], training_freeze_snapshot(model)
                            ),
                            global_step=global_step,
                        )
                        _atomic_json(freeze_audit, root / "freeze_audit.json")
                else:
                    skipped_updates += 1
                    epoch_skips += 1
                total_loss += loss.detach()
                batch_count += 1
                sample_count += int(batch["im_A"].shape[0])
                if white_augmentation_padding:
                    for key, value in batch.items():
                        if key.startswith("padding_") and key.endswith("_fraction"):
                            metrics_sum[key] = (
                                metrics_sum.get(key, torch.zeros((), device=device))
                                + value.float().mean().detach()
                            )
                if independent_viewports:
                    for key in (
                        "viewport_applied",
                        "viewport_fallback",
                        "viewport_actual_physical_valid_fraction",
                        "viewport_actual_supervision_valid_fraction",
                        "viewport_actual_positive_queries",
                    ):
                        value = batch[key].float().mean().detach()
                        metrics_sum[key] = (
                            metrics_sum.get(key, torch.zeros((), device=device)) + value
                        )
                for key, value in getattr(loss_fn, "last_metrics", {}).items():
                    if torch.is_tensor(value) and value.numel() == 1:
                        metrics_sum[key] = (
                            metrics_sum.get(key, torch.zeros((), device=device))
                            + value.detach()
                        )
                if did_update:
                    metrics_sum["gradient_norm"] = (
                        metrics_sum.get("gradient_norm", torch.zeros((), device=device))
                        + norm.detach()
                    )
                next_epoch, next_batch = epoch, batch_idx + 1
                if max_steps is not None and global_step >= max_steps:
                    stop = True
                    break
            complete = next_batch >= epoch_batch_count
            if complete:
                next_epoch, next_batch = epoch + 1, 0
            record = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "train_loss": float(total_loss.cpu()) / max(1, batch_count),
                "batches": batch_count,
                "samples": sample_count,
                "epoch_complete": complete,
                "optimizer_updates": epoch_updates,
                "skipped_updates": epoch_skips,
                "attempted_steps": attempted_steps,
                "total_skipped_updates": skipped_updates,
                "learning_rate": next(
                    (
                        group["lr"]
                        for group in optimizer.param_groups
                        if group.get("name") == "decoder"
                    ),
                    optimizer.param_groups[0]["lr"],
                ),
                "epoch_s": time.perf_counter() - epoch_started,
                "elapsed_s": time.perf_counter() - started,
                "train_metrics": {
                    k: float(v.cpu())
                    / max(1, epoch_updates if k == "gradient_norm" else batch_count)
                    for k, v in metrics_sum.items()
                },
            }
            if grouped_learning_rates:
                record["learning_rates"] = {
                    group["name"]: group["lr"] for group in optimizer.param_groups
                }
            record["steps_per_second"] = epoch_updates / max(record["epoch_s"], 1e-12)
            record["batches_per_second"] = batch_count / max(record["epoch_s"], 1e-12)
            if device.type == "cuda":
                record["peak_allocated_mib"] = torch.cuda.max_memory_allocated(
                    device
                ) / (1024**2)
                record["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / (
                    1024**2
                )
            is_final = stop or epoch + 1 == epochs
            if (epoch + 1) % validation_every == 0 or is_final:
                (
                    record["validation"],
                    record["preservation"],
                    record["checkpoint_eligible"],
                ) = validate(epoch + 1)
            history.write(json.dumps(record) + "\n")
            print(
                f"[{log_flag}] epoch={epoch+1}/{epochs} step={global_step} loss={record['train_loss']:.6f}"
                + (
                    f" val_epe={record['validation']['epe_px']:.4f}px"
                    if "validation" in record
                    else ""
                ),
                flush=True,
            )
            if complete and (epoch + 1) % checkpoint_save_step == 0:
                save_weights(root / f"adapted_model_epoch_{epoch+1}.pth")
            if not is_final and (
                "validation" in record
                or (complete and (epoch + 1) % checkpoint_save_step == 0)
            ):
                save_progress(next_epoch, next_batch)
            if (
                patience is not None
                and epoch + 1 >= min_epochs
                and "validation" in record
                and stale_validations >= patience
            ):
                stop = True
            if stop:
                break
        if grouped_learning_rates:
            freeze_audit["terminal"] = dict(
                compare_freeze_snapshot(
                    freeze_audit["initial"],
                    training_freeze_snapshot(model),
                    require_cnn_update=not freeze_cnn and global_step > 0,
                ),
                global_step=global_step,
            )
            _atomic_json(freeze_audit, root / "freeze_audit.json")
            last_saved_token = (
                None  # Include terminal evidence even after an epoch checkpoint.
            )
        save_progress(next_epoch, next_batch)
    result = {
        "best_path": str(best_path),
        "last_path": str(last_path),
        "resume_path": str(resume_output),
        "history_path": str(history_path),
        "global_step": global_step,
        "best_metric": best_metric,
        "best_epoch": best_epoch,
        "optimizer_steps": global_step,
        "attempted_steps": attempted_steps,
        "skipped_updates": skipped_updates,
        "best_validation_at_initialization": best_epoch == 0,
        "baseline_preservation": baseline_preservation,
        "best_validation_metrics": best_validation_metrics,
        "best_preservation_metrics": best_preservation_metrics,
        "preservation_validation": bool(preservation_validation),
        "preservation_tolerance_px": preservation_tolerance_px,
        "elapsed_s": time.perf_counter() - started,
        "metric_scope": "held_out_synthetic_transforms",
    }
    if grouped_learning_rates:
        result.update(
            optimizer_groups=optimizer_groups,
            freeze_audit_path=str(root / "freeze_audit.json"),
            learning_rates={
                group["name"]: group["lr"] for group in optimizer.param_groups
            },
        )
    _atomic_json(result, root / "result.json")
    training_iterator = loader = optimizer = scaler = model = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
