"""Training augmentation canvas support. Original image data and spatial GT are read only."""

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_propagation, generate_binary_structure
import torch


PADDING_CONFIG = {
    "geometric_padding": "any supported resize-kernel contribution from PIL affine's out-of-canvas fill",
    "existing_exterior": "pure RGB255 connected to original RGB boundary by 4-neighbour paths; only entirely exterior output footprints",
    "final_fill": "RGB255 after colour jitter, signed palette, crop, antialiased bilinear resize, and normalization",
    "native_fill": "restore solid geometry padding and fully supported original exterior immediately after all photometrics, before crop/resize",
    "photometric_statistics": "legacy geometric black fill used in photometric scratch image for identical valid-tissue contrast",
}


def original_exterior(raw):
    """Classify only the four-connected, exactly white component(s) touching the original frame."""
    rgb = np.asarray(raw)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("White padding expects RGB input")
    white = (rgb == 255).all(-1)
    seed = np.zeros_like(white)
    seed[0] = white[0]
    seed[-1] = white[-1]
    seed[:, 0] = white[:, 0]
    seed[:, -1] = white[:, -1]
    outside = binary_propagation(
        seed, structure=generate_binary_structure(2, 1), mask=white
    )
    # Nonzero values indicate a real non-exterior contribution. Float mode avoids
    # dropping small bilinear contributions during affine and antialiased resize.
    return Image.fromarray((~outside).astype(np.float32))


class WhiteCanvas:
    def __init__(self, raw, original_nonexterior, matrix, size):
        inv = tuple(np.linalg.inv(matrix)[:2].reshape(-1))

        def warp(im, fill):
            return im.transform(
                size,
                Image.Transform.AFFINE,
                inv,
                resample=Image.Resampling.BILINEAR,
                fillcolor=fill,
            )

        self.rgb = warp(raw, (255, 255, 255))
        # This mask is independent of tissue color. PIL distinguishes outside fill
        # from in-bounds sampling using exactly the same mapping as for the RGB.
        inside = warp(Image.new("L", raw.size, 255), 0)
        self.outside = ImageOps.invert(inside)
        self.nonexterior = warp(original_nonexterior, 0.0)

    def photometric_input(self):
        # Same global statistics as the established ColorJitter/contrast pipeline.
        # The scratch colors in geometrical padding never enter final model inputs.
        scratch = self.rgb.copy()
        scratch.paste((0, 0, 0), mask=self.outside)
        return scratch

    def restore_native(self, augmented):
        """Restore the visible native augmentation after all photometrics, before interpolation."""
        native_protected = Image.fromarray(
            (np.asarray(self.nonexterior) == 0).astype(np.uint8) * 255
        )
        native = augmented.copy()
        native.paste((255, 255, 255), mask=native_protected)
        return native, native_protected

    def finish(self, augmented, crop, resize_hw, transform, normalization):
        native, protected = self.restore_native(augmented)
        if crop is None:
            crop = (0, 0, *augmented.size)
        size = tuple(reversed(resize_hw))
        geometric = (
            self.outside.crop(crop).convert("F").resize(size, Image.Resampling.BILINEAR)
        )
        nonexterior = self.nonexterior.crop(crop).resize(
            size, Image.Resampling.BILINEAR
        )
        # Use a positive unsupported mass, rather than subtracting a coverage
        # value from 1, so true internal numerical rounding cannot mark padding.
        pad = torch.from_numpy(np.asarray(geometric) > 0)
        original_white = torch.from_numpy(np.asarray(nonexterior) == 0) & ~pad
        mask = pad | original_white
        # A tissue/exterior mixture retains its genuine tissue contribution and
        # the correct antialiased *white* boundary. Fully interior pixels stay exact.
        touched = (
            protected.crop(crop).convert("F").resize(size, Image.Resampling.BILINEAR)
        )
        mixed_exterior = torch.from_numpy(np.asarray(touched) > 0) & ~mask
        tensor = transform(native.crop(crop))
        mean = tensor.new_tensor(normalization["mean"]).view(3, 1, 1)
        std = tensor.new_tensor(normalization["std"]).view(3, 1, 1)
        tensor = torch.where(mask[None], (1.0 - mean) / std, tensor)
        return tensor, mask, pad, original_white, mixed_exterior
