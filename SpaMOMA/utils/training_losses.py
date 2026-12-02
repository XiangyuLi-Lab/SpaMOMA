"""Dense adaptation losses using align_corners=False pixel centres.

Ground-truth coordinates are zero-based pixel centres in the resized target
image. Classification labels are obtained from the regular class grid without
materialising a [B, classes, H, W, 2] distance tensor.
"""

from .training_geometry import pixel_to_normalized, nearest_grid_indices

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_mean(values, mask):
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1)


def regional_cross_entropy(per_pixel, visible, original):
    """Balance occupied 4x4 source tiles and emphasize the harder half in each image."""
    batch, height, width = per_pixel.shape
    tile_h, tile_w = (height + 3) // 4, (width + 3) // 4
    pad = (0, 4 * tile_w - width, 0, 4 * tile_h - height)

    def tile_sums(values):
        tiles = F.pad(values, pad).reshape(batch, 4, tile_h, 4, tile_w)
        return tiles.sum((2, 4)).flatten(1)

    counts = tile_sums(visible.float())
    means = tile_sums(per_pixel * visible) / counts.clamp_min(1)
    # A few single boundary pixels should not receive the weight of a tissue region.
    eligible = counts >= min(4, tile_h * tile_w)
    n = eligible.sum(1)
    balanced = (means * eligible).sum(1) / n.clamp_min(1)
    ordered = means.masked_fill(~eligible, -1).sort(dim=1, descending=True).values
    n_hard = (n + 1) // 2
    hard = torch.arange(16, device=means.device)[None] < n_hard[:, None]
    hard_mean = (ordered * hard).sum(1) / n_hard.clamp_min(1)
    useful = n >= 2
    loss = ((balanced + hard_mean) * 0.5 * useful).sum() / useful.sum().clamp_min(1)
    return torch.where(useful.any(), loss, original), n.float().mean()


def certainty_from_geometry(target, predicted_flow, target_xy, weight):
    """Detach the known synthetic transfer error from certainty supervision."""
    with torch.no_grad():
        difference = predicted_flow.detach().float().permute(0, 2, 3, 1) - target_xy
        # A normalized radius of .04 corresponds to 2% of the full side.
        quality = torch.exp(-0.5 * (difference / 0.04).square().sum(-1))
        return target * ((1 - weight) + weight * quality)


class RobustLosses(nn.Module):
    def __init__(
        self,
        ce_weight=0.01,
        local_loss=True,
        local_dist=4.0,
        local_largest_scale=8,
        depth_interpolation_mode="bilinear",
        alpha=1.0,
        c=1e-3,
        regional_weight=0.0,
        quality_weight=0.0,
        spread_weight=0.0,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.local_loss = local_loss
        self.local_dist = local_dist
        self.local_largest_scale = local_largest_scale
        self.depth_interpolation_mode = depth_interpolation_mode
        self.alpha = alpha
        self.c = c
        self.regional_weight = regional_weight
        self.quality_weight = quality_weight
        self.spread_weight = spread_weight
        # Detached device tensors: the caller decides when to synchronize/log.
        self.last_metrics = {}

    def gm_cls_loss(self, x2, prob, scale_gm_cls, gm_certainty, scale, gm_flow=None):
        with torch.no_grad():
            gt_indices = nearest_grid_indices(x2, scale_gm_cls.shape[1])
        per_pixel = F.cross_entropy(scale_gm_cls.float(), gt_indices, reduction="none")
        cls_loss = _masked_mean(per_pixel, prob > 0.99)
        if self.regional_weight:
            regional, tiles = regional_cross_entropy(per_pixel, prob > 0.99, cls_loss)
            self.last_metrics.update(
                region_loss=regional.detach(), region_tiles=tiles.detach()
            )
            cls_loss = torch.lerp(cls_loss, regional, self.regional_weight)
        certainty_target = prob
        if self.quality_weight:
            certainty_target = certainty_from_geometry(
                prob, gm_flow, x2, self.quality_weight
            )
            self.last_metrics[f"global_quality_target_{scale}"] = _masked_mean(
                certainty_target, prob > 0.99
            )
        certainty_loss = F.binary_cross_entropy_with_logits(
            gm_certainty[:, 0].float(), certainty_target
        )
        return {
            f"gm_certainty_loss_{scale}": certainty_loss,
            f"gm_cls_loss_{scale}": cls_loss,
        }

    def regression_loss(
        self,
        x2,
        prob,
        flow,
        certainty,
        scale,
    ):
        epe = (flow.permute(0, 2, 3, 1).float() - x2).norm(dim=-1)
        certainty_target = prob
        if self.quality_weight:
            certainty_target = certainty_from_geometry(
                prob, flow, x2, self.quality_weight
            )
            self.last_metrics[f"match_quality_target_{scale}"] = _masked_mean(
                certainty_target, prob > 0.99
            )
        ce_loss = F.binary_cross_entropy_with_logits(
            certainty[:, 0].float(), certainty_target
        )
        a = self.alpha[scale] if isinstance(self.alpha, dict) else self.alpha
        cs = self.c * scale
        robust_error = cs**a * ((epe / cs).square() + 1).pow(a / 2)
        reg_loss = _masked_mean(robust_error, prob > 0.99)
        return {
            f"delta_certainty_loss_{scale}": ce_loss,
            f"delta_regression_loss_{scale}": reg_loss,
        }

    def forward(self, corresps, batch):
        # Normalize once, outside the pyramid loop. Do not mutate dataset data.
        gt_coordinates = batch["gt_correspondence"].float()
        height_gt, width_gt = gt_coordinates.shape[1:3]
        gt_normalized = pixel_to_normalized(gt_coordinates, height_gt, width_gt)
        gt_valid_mask = batch.get("gt_valid_mask")
        if gt_valid_mask is None:
            gt_valid_mask = torch.ones_like(gt_coordinates[..., 0])
        gt_valid_mask = gt_valid_mask.float()
        pixel_scale = gt_coordinates.new_tensor((width_gt / 2, height_gt / 2))
        previous_epe = None
        total_loss = gt_coordinates.new_zeros(())
        self.last_metrics = {}

        # Local supervision always proceeds from coarse to fine.
        for scale in sorted(corresps, reverse=True):
            predictions = corresps[scale]
            flow = predictions["flow"]
            certainty = predictions["certainty"]
            height, width = flow.shape[-2:]
            interpolation = {
                "size": (height, width),
                "mode": self.depth_interpolation_mode,
            }
            if self.depth_interpolation_mode in ("bilinear", "bicubic"):
                interpolation["align_corners"] = False
            gt_warp = F.interpolate(
                gt_normalized.permute(0, 3, 1, 2),
                **interpolation,
            ).permute(0, 2, 3, 1)
            valid = F.interpolate(
                gt_valid_mask[:, None],
                size=(height, width),
                mode="nearest-exact",
            )[:, 0].clamp(0, 1)
            probability = valid
            if (
                self.local_largest_scale >= scale
                and self.local_loss
                and previous_epe is not None
            ):
                distance = (
                    self.local_dist[scale]
                    if isinstance(self.local_dist, dict)
                    else self.local_dist
                )
                # Preserve the original local-learning threshold. It is a
                # normalized-error hyperparameter, separate from GT geometry.
                prior_error = F.interpolate(
                    previous_epe[:, None],
                    size=(height, width),
                    mode="nearest-exact",
                )[:, 0]
                radius = (2 / 512) * (distance * scale)
                local_mask = prior_error < radius
                probability = valid * local_mask

            if predictions.get("gm_cls") is not None:
                gm_losses = self.gm_cls_loss(
                    gt_warp,
                    probability,
                    predictions["gm_cls"],
                    predictions["gm_certainty"],
                    scale,
                    predictions.get("flow_pre_delta"),
                )
                total_loss = (
                    total_loss
                    + self.ce_weight * gm_losses[f"gm_certainty_loss_{scale}"]
                    + gm_losses[f"gm_cls_loss_{scale}"]
                )
            delta_losses = self.regression_loss(
                gt_warp, probability, flow, certainty, scale
            )
            total_loss = (
                total_loss
                + self.ce_weight * delta_losses[f"delta_certainty_loss_{scale}"]
                + delta_losses[f"delta_regression_loss_{scale}"]
            )

            if self.spread_weight and scale in (16, 1):
                from .spread_inliers import spread_inlier_loss

                spread, info = spread_inlier_loss(flow, certainty, gt_warp, valid)
                total_loss = total_loss + 0.5 * self.spread_weight * spread
                self.last_metrics.update(
                    {f"{key}_{scale}": value for key, value in info.items()}
                )
                self.last_metrics[f"spread_loss_{scale}"] = spread.detach()
            error = flow.permute(0, 2, 3, 1).detach().float() - gt_warp
            previous_epe = error.norm(dim=-1)
            epe_pixels = (error * pixel_scale).norm(dim=-1)
            self.last_metrics.update(
                {
                    f"valid_fraction_{scale}": valid.detach().mean(),
                    f"supervised_fraction_{scale}": probability.detach().mean(),
                    f"epe_px_{scale}": _masked_mean(epe_pixels, valid > 0.99),
                    f"supervised_epe_px_{scale}": _masked_mean(
                        epe_pixels, probability > 0.99
                    ),
                    f"certainty_{scale}": certainty.detach().sigmoid().mean(),
                }
            )
        return total_loss
