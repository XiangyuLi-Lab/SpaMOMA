"""RoMa adapter with explicit local weights and isolated sampling RNG."""

from pathlib import Path
import importlib.util
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from ..romatch.models.model_zoo import roma_model
from .match_selection import validate_selection_config, spatial_balanced_indices
from ..romatch.utils.utils import strict_inference_autocast


def configure_inference_precision(model, dtype):
    """Configure every registered autocast owner once, before first inference.

    Parameters, buffers, module training modes and RNG are untouched. DINO is
    intentionally outside module registration; its encoder uses this dtype
    when running/casting that frozen backbone and when forming its cache key.
    """
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("Inference dtype must be float32, bfloat16 or float16")
    enabled = dtype != torch.float32
    configured = {}
    for name, module in model.named_modules():
        fields = {}
        if hasattr(module, "amp_dtype"):
            module.amp_dtype = dtype
            fields["amp_dtype"] = str(dtype)
        if hasattr(module, "amp") and isinstance(module.amp, bool):
            # An explicitly disabled local owner can be a numerical guard.
            # Preserve it in reduced precision; FP32 disables every bool owner.
            module.amp = module.amp and enabled
            fields["amp"] = module.amp
        if fields:
            configured[name or "<root>"] = fields
    return {
        "requested_dtype": str(dtype),
        "autocast_requested": enabled,
        "registered_autocast_owners": configured,
        "cpu_and_mps_autocast_policy": "disabled by get_autocast_params",
        "float32_kernel_policy": {
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "policy_changed": False,
        },
    }


def _strict_precision_requested(conf):
    value = conf.get("strict_inference_precision", False)
    if not isinstance(value, bool):
        raise ValueError("strict_inference_precision must be a boolean")
    return value


class Roma:
    def __init__(self, weights_path=None, conf=None):
        self.conf = dict(conf or {})
        _strict_precision_requested(self.conf)
        validate_selection_config(self.conf)
        base = Path(__file__).resolve().parents[1] / "check_points"
        weights_path = (
            Path(weights_path or base / "roma_outdoor.pth").expanduser().resolve()
        )
        dino_path = (
            Path(self.conf.get("dinov2_path") or base / "dinov2_vitl14_pretrain.pth")
            .expanduser()
            .resolve()
        )
        for path in (weights_path, dino_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Explicit local model weight is missing: {path}"
                )
        self.device = torch.device(
            self.conf.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        resolution = self.conf.get("inference_resolution", 560)
        resolution = (
            (resolution, resolution)
            if isinstance(resolution, int)
            else tuple(resolution)
        )
        precision = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }
        dtype = precision[self.conf.get("inference_precision", "fp32")]
        custom = (
            self.device.type == "cuda"
            and importlib.util.find_spec("local_corr") is not None
        )
        print(
            f"Loading RoMa: {weights_path}; DINO: {dino_path}; resolution: {resolution}",
            flush=True,
        )
        weights = torch.load(weights_path, map_location="cpu", weights_only=True)
        dino_weights = torch.load(dino_path, map_location="cpu", weights_only=True)
        self.net = roma_model(
            resolution=resolution,
            upsample_preds=False,
            weights=weights,
            dinov2_weights=dino_weights,
            device=self.device,
            amp_dtype=dtype,
            use_custom_corr=custom,
        ).eval()
        if _strict_precision_requested(self.conf):
            self.precision_policy = configure_inference_precision(self.net, dtype)
        self.weights_path, self.dinov2_path = str(weights_path), str(dino_path)
        del weights, dino_weights

    def __call__(self, data):
        return self.forward(data)

    def _tensor_input(self, image):
        image = image if image.ndim == 4 else image[None]
        image = image.to(device=self.device, dtype=torch.float32)
        size = self.net.get_output_resolution()
        if tuple(image.shape[-2:]) != tuple(size):
            image = F.interpolate(
                image, size=size, mode="bilinear", align_corners=False, antialias=True
            )
        mean = image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return (image - mean) / std

    @torch.inference_mode()
    def forward(self, data):
        options = validate_selection_config(self.conf)
        a, b = data["image0"], data["image1"]
        ha, wa = a.shape[-2:]
        hb, wb = b.shape[-2:]
        if self.conf.get("tensor_input", False):
            a, b = self._tensor_input(a), self._tensor_input(b)
        else:

            def to_pil(image):
                if image.ndim == 4:
                    image = image[0]
                pixels = image.detach().cpu().numpy().transpose(1, 2, 0) * 255
                return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))

            a, b = to_pil(a), to_pil(b)
        if _strict_precision_requested(self.conf):
            with strict_inference_autocast():
                warp, certainty = self.net.match(a, b, device=self.device)
        else:
            warp, certainty = self.net.match(a, b, device=self.device)
        selected, diagnostics = spatial_balanced_indices(
            warp,
            certainty,
            num=options["max_keypoints"],
            threshold=options["match_threshold"],
            grid_size=options["spatial_grid_size"],
            pool_factor=options["spatial_pool_factor"],
            valid_mask=data.get("selection_mask"),
        )
        indices = torch.as_tensor(selected, device=warp.device, dtype=torch.long)
        matches, confidence = (
            warp.reshape(-1, 4)[indices],
            certainty.reshape(-1)[indices],
        )
        raw_confidence = confidence
        diagnostics["mconf_semantics"] = "raw_model_probability"
        diagnostics["raw_confidence_key"] = "raw_confidence"
        if getattr(self.net, "symmetric", False):
            width = warp.shape[-2]
            columns = indices.remainder(width)
            diagnostics["symmetric_half_counts"] = {
                "A_to_B": int((columns < width // 2).sum()),
                "B_to_A": int((columns >= width // 2).sum()),
            }
        points_a, points_b = self.net.to_pixel_coordinates(matches, ha, wa, hb, wb)
        # Convert RoMa edge coordinates to zero-based OpenCV pixel centers.
        points_a, points_b = points_a - 0.5, points_b - 0.5
        diagnostics["coordinate_convention"] = "opencv_pixel_center"
        return {
            "keypoints0": points_a,
            "keypoints1": points_b,
            "mconf": confidence,
            "raw_confidence": raw_confidence,
            "sample_indices": indices,
            "selection_diagnostics": diagnostics,
            "corresps": {"warp": warp, "certainty": certainty},
        }
