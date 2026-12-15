"""Build a 32³ RGBA LUT from aligned original and color-graded images.

Requires Pillow, NumPy and SciPy. The file is stored with red as the fastest axis,
matching the Vulkan 3D image upload in WorldRenderer.cpp.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def build_lut(original: Path, graded: Path, output: Path) -> None:
    source = np.asarray(Image.open(original).convert("RGB"), dtype=np.uint8)
    target = np.asarray(Image.open(graded).convert("RGB"), dtype=np.uint8)
    if source.shape != target.shape:
        raise ValueError("Original and graded images must have the same dimensions")

    source_pixels = source.reshape(-1, 3)
    target_pixels = target.reshape(-1, 3)
    cells = source_pixels.astype(np.uint16) * 32 // 256
    red, green, blue = cells.T
    sums = np.zeros((32, 32, 32, 3), dtype=np.float64)
    counts = np.zeros((32, 32, 32), dtype=np.int64)
    np.add.at(counts, (blue, green, red), 1)
    for channel in range(3):
        np.add.at(sums[..., channel], (blue, green, red), target_pixels[:, channel])

    filled = counts > 0
    if not np.any(filled):
        raise ValueError("The original image contains no pixels")
    average = np.zeros_like(sums)
    average[filled] = sums[filled] / counts[filled, None]
    nearest = distance_transform_edt(~filled, return_distances=False, return_indices=True)
    average[~filled] = average[tuple(axis[~filled] for axis in nearest)]

    lut = np.empty((32, 32, 32, 4), dtype=np.uint8)
    lut[..., :3] = np.rint(average).clip(0, 255).astype(np.uint8)
    lut[..., 3] = 255
    output.write_bytes(lut.tobytes())
    print(f"Filled {np.count_nonzero(filled)} of 32768 cells from the image pair")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("graded", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_lut(args.original, args.graded, args.output)
