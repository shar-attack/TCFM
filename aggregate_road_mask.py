"""
Aggregate road coverage across samples to build a global road mask.

- Loads Y.npy (shape: N, T, H, W) and derives per-pixel road presence via |Y| > thresh.
- Focuses on a single time index (default t=0) without mixing timesteps.
- Aggregates across samples to form:
    * road_union: boolean mask, 1 if any sample marks this pixel as road
    * road_count: integer count of how many samples mark this pixel as road
- Saves .npy outputs and simple PNG visualizations (union and count heatmap).

Usage example:
    conda activate dl
    python kyl/tcfm/aggregate_road_mask.py \
        --y-npy kyl/tcfm/data_chengdu/train/Y.npy \
        --output kyl/tcfm/outputs/road_union_t0 \
        --thresh 1e-3 \
        --time-index 0
"""

import os
import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image


def build_global_masks_from_slice(Y_slice: np.ndarray, thresh: float = 1e-3):
    """Compute union and count masks from a single time slice.

    Args:
        Y_slice: ndarray (N, H, W) for a fixed time index
        thresh: absolute threshold to detect road pixels
    Returns:
        road_union: (H, W) bool
        road_count: (H, W) int
    """
    # Road present if magnitude exceeds threshold
    road_mask = (np.abs(Y_slice) > thresh)  # (N, H, W) bool
    # Count over samples
    road_count = road_mask.sum(axis=0)  # (H, W)
    road_union = road_count > 0
    return road_union, road_count


def save_visualizations(road_union: np.ndarray, road_count: np.ndarray, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Union mask PNG
    union_uint8 = (road_union.astype(np.uint8) * 255)
    Image.fromarray(union_uint8).save(output_dir / "road_union.png")

    # Count heatmap (normalize for visualization)
    vmax = road_count.max() if road_count.max() > 0 else 1
    count_norm = (road_count / vmax * 255).astype(np.uint8)
    Image.fromarray(count_norm).save(output_dir / "road_count.png")

    # Matplotlib version with colorbar
    plt.figure(figsize=(6, 5))
    plt.imshow(road_count, cmap="magma")
    plt.colorbar(label="Road occurrences")
    plt.title("Road Count Heatmap")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "road_count_heatmap.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--y-npy", type=str, required=True, help="Path to Y.npy (N,T,H,W)")
    parser.add_argument("--output", type=str, default="kyl/tcfm/outputs/road_union", help="Output directory")
    parser.add_argument("--thresh", type=float, default=1e-3, help="Abs threshold to detect road (default: 1e-3)")
    parser.add_argument("--time-index", type=int, default=0, choices=[0,1], help="Time index to use (0 or 1)")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional limit on number of samples")
    args = parser.parse_args()

    y_path = Path(args.y_npy)
    out_dir = Path(args.output)

    print(f"Loading Y from {y_path} ...")
    Y = np.load(y_path)  # (N, T, H, W)
    if args.max_samples is not None:
        Y = Y[: args.max_samples]
        print(f"Truncated to first {args.max_samples} samples for aggregation")

    print(f"Y shape: {Y.shape}")
    if args.time_index not in (0, 1):
        raise ValueError(f"time-index must be 0 or 1, got {args.time_index}")
    Y_slice = Y[:, args.time_index]  # (N, H, W)
    print(f"Using time-index t={args.time_index} for aggregation")
    road_union, road_count = build_global_masks_from_slice(Y_slice, thresh=args.thresh)

    print(f"Road union coverage: {road_union.sum()} pixels ({road_union.mean()*100:.2f}%)")
    print(f"Road count max: {road_count.max()}, mean: {road_count.mean():.2f}")

    # Save arrays
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "road_union.npy", road_union.astype(np.uint8))
    np.save(out_dir / "road_count.npy", road_count.astype(np.int32))

    # Save quick visualizations
    save_visualizations(road_union, road_count, out_dir)
    print(f"Saved visualizations to {out_dir}")


if __name__ == "__main__":
    main()
