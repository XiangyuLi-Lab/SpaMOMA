"""Deterministic signed RGB permutations, independent of all trainer RNGs.

Applied to the complete rendered support canvas, after the old ColorJitter.
This is photometric AND canvas-style augmentation; it does not alter geometry.
"""

import hashlib
import itertools
import random

import numpy as np
from PIL import Image


PERMUTATIONS = tuple(itertools.permutations(range(3)))
AUGMENTATION_CONFIG = {
    "version": "SpaMOMA/signed-palette-v1",
    "distribution": "uniform_48_including_identity",
    "order": "itertools_permutations_RGB_then_complement_bits_RGB",
    "application": "entire_support_RGB_uint8_after_old_spatial_and_ColorJitter",
    "rng": "sha256(version/sample_seed),local_python_Random_randrange48",
    "validation": "disabled_canonical",
}


def validate_enabled(value):
    if type(value) is not bool:
        raise ValueError("support_signed_palette must be a bool")
    return value


def palette_index(sample_seed):
    digest = hashlib.sha256(
        (AUGMENTATION_CONFIG["version"] + "/" + str(int(sample_seed))).encode("ascii")
    ).digest()
    return random.Random(int.from_bytes(digest, "big")).randrange(48)


def transform_rgb(image, index):
    if image.mode != "RGB":
        raise ValueError("Signed palette requires an RGB image")
    if type(index) is not int or not 0 <= index < 48:
        raise ValueError("Signed palette index must be an integer in [0,48)")
    permutation = PERMUTATIONS[index // 8]
    complements = tuple(bool(index & (1 << axis)) for axis in range(3))
    rgb = np.asarray(image, dtype=np.uint8)
    output = np.ascontiguousarray(rgb[..., permutation]).copy()
    for axis, complement in enumerate(complements):
        if complement:
            output[..., axis] = 255 - output[..., axis]
    return Image.fromarray(output), permutation, complements


def apply_signed_palette(image, sample_seed):
    index = palette_index(sample_seed)
    output, permutation, complements = transform_rgb(image, index)
    return output, {
        "index": index,
        "permutation": permutation,
        "complements": complements,
    }
