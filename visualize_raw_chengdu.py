"""
Visualize raw ChengDu test data from RATFM: X.npy, Y.npy, ext.npy.
Produces per-sample panels: low-res X (upsampled), high-res Y, and ext features.
"""

import os
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import zoom


def to01(arr: np.ndarray) -> np.ndarray:
    a_min, a_max = float(np.nanmin(arr)), float(np.nanmax(arr))
    if a_max > a_min:
        out = (arr - a_min) / (a_max - a_min)
    else:
        out = np.zeros_like(arr)
    return out


def upsample(arr: np.ndarray, target_hw: int) -> np.ndarray:
    # arr: (H, W) to (target_hw, target_hw)
    if arr.shape[0] == target_hw and arr.shape[1] == target_hw:
        return arr
    scale = target_hw / arr.shape[0]
    return zoom(arr, scale, order=1)


def visualize_sample(x_item: np.ndarray, y_item: np.ndarray, ext_item: np.ndarray, out_path: Path, sample_name: str):
    """
    x_item: (T, 16, 16) or (2, 16, 16)
    y_item: (T, 64, 64) or (2, 64, 64)
    ext_item: (F,) e.g., (5,)
    """
    # ensure shapes
    assert x_item.ndim == 3 and y_item.ndim == 3
    T = x_item.shape[0]
    Ht, Wt = y_item.shape[1], y_item.shape[2]

    # Choose up to 2 timesteps to visualize
    tids = list(range(min(2, T)))

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # Row 1: Y high-res frames
    for i, t in enumerate(tids):
        y_norm = to01(y_item[t])
        im = axes[0, i].imshow(y_norm, cmap="viridis", interpolation="nearest")
        axes[0, i].set_title(f"Y (t={t}) 64x64", fontsize=11)
        axes[0, i].axis("off")
        plt.colorbar(im, ax=axes[0, i], fraction=0.046, pad=0.04)

    # Row 1 col 3: ext bar chart
    axes[0, 2].bar(np.arange(len(ext_item)), ext_item, color="#4e79a7")
    axes[0, 2].set_title("ext features", fontsize=11)
    axes[0, 2].set_xlabel("feature index")

    # Row 2: X low-res frames upsampled to 64x64
    for i, t in enumerate(tids):
        x_up = upsample(x_item[t], Ht)
        x_norm = to01(x_up)
        im = axes[1, i].imshow(x_norm, cmap="hot", interpolation="nearest")
        axes[1, i].set_title(f"X upsampled (t={t}) 16→64", fontsize=11)
        axes[1, i].axis("off")
        plt.colorbar(im, ax=axes[1, i], fraction=0.046, pad=0.04)

    # Row 2 col 3: difference Y - X_up (t=0) as a quick check
    if len(tids) > 0:
        x0 = upsample(x_item[tids[0]], Ht)
        diff = y_item[tids[0]] - x0
        diff_norm = to01(diff)
        im = axes[1, 2].imshow(diff_norm, cmap="bwr", interpolation="nearest")
        axes[1, 2].set_title("Diff (Y - X_up) t=0", fontsize=11)
        axes[1, 2].axis("off")
        plt.colorbar(im, ax=axes[1, 2], fraction=0.046, pad=0.04)

    fig.suptitle(sample_name, fontsize=13)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main(data_dir: str, output_dir: str, samples: int):
    data_dir = Path(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = np.load(data_dir / "X.npy")  # (N, T, 16, 16)
    Y = np.load(data_dir / "Y.npy")  # (N, T, 64, 64)
    ext = np.load(data_dir / "ext.npy")  # (N, F)

    N = X.shape[0]
    print(f"Loaded: X{X.shape} Y{Y.shape} ext{ext.shape}")

    num = min(samples, N)
    for i in range(num):
        x_item = X[i]
        y_item = Y[i]
        ext_item = ext[i]
        out_path = out_dir / f"chengdu_test_{i:04d}.png"
        visualize_sample(x_item, y_item, ext_item, out_path, sample_name=f"ChengDu test #{i}")
        print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True, help="Path to ChengDu/test directory")
    parser.add_argument("--output", type=str, default="kyl/tcfm/outputs/raw_chengdu_test_viz", help="Output directory")
    parser.add_argument("--samples", type=int, default=8, help="Number of samples to visualize")
    args = parser.parse_args()

    main(args.data_dir, args.output, args.samples)
