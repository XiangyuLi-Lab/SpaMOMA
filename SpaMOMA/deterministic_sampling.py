"""Reproducible derivatives for RoMa's 2D refiner feature sampling."""
from functools import lru_cache

import torch
from torch.nn import functional as F

_MODES = {"bilinear": 0, "nearest": 1, "bicubic": 2}
_PADDING = {"zeros": 0, "border": 1, "reflection": 2}


@lru_cache(maxsize=4)
def _zero_features(shape, dtype):
    return torch.zeros(shape, dtype=dtype, device="cpu")


class _DeterministicGridSample(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, grid, mode, padding_mode, align_corners):
        result = F.grid_sample(features, grid, mode=mode, padding_mode=padding_mode,
                               align_corners=align_corners)
        ctx.save_for_backward(features, grid)
        ctx.options = (_MODES[mode], _PADDING[padding_mode], align_corners)
        ctx.compute_dtype = torch.float64 if result.dtype == torch.float64 else torch.float32
        return result

    @staticmethod
    def backward(ctx, grad_output):
        features, grid = ctx.saved_tensors
        need_features, need_grid = ctx.needs_input_grad[:2]
        # CUDA's native gradient scatters with atomic additions. The CPU kernel
        # partitions batches and accumulates collisions in a fixed order.
        def cpu(tensor):
            return tensor.to(device="cpu", dtype=ctx.compute_dtype).contiguous()
        # With a detached sampling grid, the feature gradient depends only on
        # the sampling coordinates and upstream gradient. Keep the original
        # contiguous CPU kernel and its accumulation order, but omit the D2H
        # copy of feature values. Grid derivatives still require real features.
        if need_grid:
            source = cpu(features)
        elif features.numel() * ctx.compute_dtype.itemsize <= 64 * 1024**2:
            source = _zero_features(tuple(features.shape), ctx.compute_dtype)
        else:
            source = torch.zeros(features.shape, dtype=ctx.compute_dtype, device="cpu")
        grad_features, grad_grid = torch.ops.aten.grid_sampler_2d_backward.default(
            cpu(grad_output), source, cpu(grid), *ctx.options, (need_features, need_grid))
        return (grad_features.to(features) if need_features else None,
                grad_grid.to(grid) if need_grid else None, None, None, None)


def sample_features(features, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    if features.is_cuda and torch.is_grad_enabled() and (features.requires_grad or grid.requires_grad):
        return _DeterministicGridSample.apply(features, grid, mode, padding_mode, align_corners)
    return F.grid_sample(features, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)


def configure_refiners(model):
    from .romatch.models.matcher import ConvRefiner
    from .romatch.models.transformer.layers.attention import MemEffAttention
    for layer in model.modules():
        if isinstance(layer, ConvRefiner):
            layer.sample_features = sample_features
            # External local_corr does not take part in PyTorch's deterministic
            # dispatch. Use the existing native correlation for both replicas.
            layer.use_custom_corr = False
        if isinstance(layer, MemEffAttention):
            layer.strict_attention = True
