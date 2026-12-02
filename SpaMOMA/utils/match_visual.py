import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
import pickle

import random
import shutil
import sys
import time
import warnings
from PIL import Image
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union


def show_affine_inliers(reference, original_source, aligned_source, record):
    """Display the inliers for the two affines using their correct pixel frames."""
    from matplotlib.collections import LineCollection

    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    for stage, ax in zip(("coarse", "fine"), axes):
        stats = record[stage]
        with np.load(stats["matches_artifact"]) as matched:
            indices = np.flatnonzero(matched["inlier_mask"])
            count = len(indices)
            indices = indices[np.linspace(0, count - 1, min(count, 100), dtype=int)]
            ref_pts = matched["reference_points"][indices]
            src_pts = matched["source_points"][indices]
        if stage == "coarse":
            source = original_source
            if "original_source_to_view" in stats:
                view = np.asarray(stats["original_source_to_view"])[:2]
                inverse = cv2.invertAffineTransform(view)
                src_pts = src_pts @ inverse[:, :2].T + inverse[:, 2]
        else:
            source = aligned_source
        h0, w0 = reference.shape[:2]
        h1, w1 = source.shape[:2]
        ax.imshow(reference, extent=(-0.5, w0 - 0.5, h0 - 0.5, -0.5))
        ax.imshow(source, extent=(w0 - 0.5, w0 + w1 - 0.5, h1 - 0.5, -0.5))
        lines = np.stack([ref_pts, src_pts + [w0, 0]], axis=1)
        ax.add_collection(
            LineCollection(lines, colors="darkcyan", linewidths=0.6, alpha=0.65)
        )
        ax.set(
            xlim=(-0.5, w0 + w1 - 0.5),
            ylim=(max(h0, h1) - 0.5, -0.5),
            title=f"{stage.title()}: {len(indices)} of {count} affine inliers",
        )
        ax.axis("off")
    fig.tight_layout()
    plt.show()
