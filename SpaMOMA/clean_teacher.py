"""Training-only distillation from a clean view with the same known geometry."""

import math
import torch
from .utils.training_geometry import coarse_targets


def distill(student, teacher, coords, valid):
    batch, classes, h, w = student.shape
    side = math.isqrt(classes)
    if teacher.shape != student.shape or side * side != classes:
        raise ValueError("Clean view must give the same class and query grid")
    subsample = (slice(None), slice(None), slice(None, None, 2), slice(None, None, 2))
    student_log = student[subsample].float().log_softmax(1)
    with torch.no_grad():
        teacher_log = teacher[subsample].float().log_softmax(1)
        gt, visible = coarse_targets(coords, valid, (h, w), classes)
        gt = gt.reshape(batch, h, w)[:, ::2, ::2]
        visible = visible.reshape(batch, h, w)[:, ::2, ::2]
        mode = teacher_log.argmax(1)
        distance = (mode % side - gt % side).square() + (
            mode // side - gt // side
        ).square()
        teacher_gt = teacher_log.gather(1, gt[:, None])[:, 0]
        student_gt = student_log.detach().gather(1, gt[:, None])[:, 0]
        # Use the clean posterior only on visible, geometrically correct modes that
        # assign more probability to the true class than the corrupted observation.
        selected = visible & (distance <= 2) & (teacher_gt > student_gt)
        weight = selected.float()
    divergence = (teacher_log.exp() * (teacher_log - student_log)).sum(1)
    loss = (weight * divergence).sum() / weight.sum().clamp_min(1)
    return loss, dict(
        clean_teacher_kl=loss.detach(),
        clean_teacher_queries=weight.sum(),
        clean_teacher_ratio=weight.sum() / visible.sum().clamp_min(1),
    )


def training_loss(model, query, outputs, batch):
    with torch.no_grad():
        features = model.encoder._dino_features(batch["im_support_clean"])
        logits = model.decoder(
            {16: query.detach()}, {16: features}, global_training_logits_only=True
        )
    return distill(
        outputs[16]["gm_cls"],
        logits,
        batch["gt_correspondence"],
        batch["gt_valid_mask"],
    )
