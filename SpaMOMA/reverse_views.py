"""Reverse the known transform between two training crops of the same slice."""

import random
import numpy as np
import torch
import torch.nn.functional as F

from .geometry import correspondence_grid


def reverse_sample(sample, seed, resize):
    if random.Random(int(seed) ^ 0xC057A).random() >= 0.5:
        return sample
    a_to_original = np.linalg.inv(sample["viewport_TA"].numpy())
    a_to_b = sample["viewport_TB"].numpy() @ a_to_original
    h, w = resize
    reverse, bounds = correspondence_grid(
        sample["viewport_B_size"].tolist(),
        sample["viewport_A_size"].tolist(),
        resize,
        np.linalg.inv(a_to_b),
    )
    target = torch.from_numpy(reverse)
    grid = 2 * (target + 0.5) / target.new_tensor((w, h)) - 1

    def transport(values, mode):
        return F.grid_sample(
            values[None].float(),
            grid[None],
            mode=mode,
            padding_mode="zeros",
            align_corners=False,
        )[0]

    valid = transport(sample["gt_valid_mask"][None], "bilinear")[0] > 0.999
    valid &= torch.from_numpy(bounds).bool() & ~sample["padding_A2_mask"].bool()
    if not valid.any():
        return sample
    sample["im_A"], sample["im_B"] = sample["im_B"], sample["im_A"]
    sample["gt_correspondence"], sample["gt_valid_mask"] = target, valid.float()
    return sample
