"""
Visualize actual dataset samples to verify data quality.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def visualize_dataset_samples(dataset_dir: str, output_dir: str, num_samples: int = 5):
    """Visualize actual dataset npz files (target + optional masks)."""
    
    dataset_path = Path(dataset_dir)
    npz_files = sorted(list(dataset_path.glob("*.npz")))[:num_samples]
    
    if not npz_files:
        print(f"No .npz files found in {dataset_dir}")
        return
    
    print(f"Found {len(npz_files)} samples to visualize")
    
    os.makedirs(output_dir, exist_ok=True)
    
    for idx, npz_file in enumerate(npz_files):
        print(f"Loading {npz_file.name}")
        data = np.load(npz_file, allow_pickle=True)

        # Required: target
        target = data["target"]

        # Optional keys (new dataset drops sparse)
        sensor_mask = data.get("sensor_mask")
        road_mask = data.get("mask")
        if road_mask is None:
            road_mask = data.get("road_mask")

        print(f"  keys: {list(data.keys())}")
        print(f"  target: shape={target.shape}, dtype={target.dtype}, range=[{target.min():.3f}, {target.max():.3f}]")
        if sensor_mask is not None:
            print(f"  sensor_mask: shape={sensor_mask.shape}, dtype={sensor_mask.dtype}, range=[{sensor_mask.min():.3f}, {sensor_mask.max():.3f}]")
        if road_mask is not None:
            print(f"  road_mask: shape={road_mask.shape}, dtype={road_mask.dtype}, range=[{road_mask.min():.3f}, {road_mask.max():.3f}]")

        def squeeze_to_2d(x: np.ndarray) -> np.ndarray:
            """Return a 2D slice for visualization."""
            if x.ndim == 2:
                return x
            if x.ndim == 3 and x.shape[0] == 1:
                return x[0]
            if x.ndim == 3 and x.shape[-1] == 1:
                return x[..., 0]
            raise ValueError(f"Unexpected array shape {x.shape}, need 2D or single-channel 3D")

        target_2d = squeeze_to_2d(target)

        sparse = None
        if sensor_mask is not None:
            mask_2d = squeeze_to_2d(sensor_mask)
            sparse = target_2d * mask_2d

        # Shared symmetric scaling around 0 for signed data
        abs_pools = [np.abs(target_2d).ravel()]
        if sparse is not None:
            abs_pools.append(np.abs(sparse).ravel())
        flat_abs = np.concatenate(abs_pools) if abs_pools else np.array([1.0])
        scale = np.percentile(flat_abs, 99.0)
        scale = max(scale, 1e-6)

        # Prepare panels dynamically
        panels = [("Target (signed)", target_2d, "seismic", -scale, scale)]
        if sparse is not None:
            panels.append(("Sparse = target * sensor_mask", sparse, "seismic", -scale, scale))
        if road_mask is not None:
            panels.append(("Road mask (0/1)", squeeze_to_2d(road_mask), "gray", 0.0, 1.0))

        ncols = len(panels)
        fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
        if ncols == 1:
            axes = [axes]

        for ax, (title, arr, cmap, vmin, vmax) in zip(axes, panels):
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{title}\n{arr.shape}", fontsize=12, fontweight="bold")
            ax.axis("off")
            plt.colorbar(im, ax=ax)

        output_path = os.path.join(output_dir, f"dataset_train_{idx:03d}.png")
        plt.tight_layout()
        plt.savefig(output_path, dpi=120, bbox_inches="tight")
        plt.close()

        print(f"  ✓ Saved: {output_path}\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="kyl/tcfm/datasets/train",
                        help="Dataset directory")
    parser.add_argument("--output", type=str, default="kyl/tcfm/outputs/dataset_viz",
                        help="Output directory")
    parser.add_argument("--samples", type=int, default=5,
                        help="Number of samples to visualize")
    
    args = parser.parse_args()
    
    visualize_dataset_samples(args.dataset, args.output, args.samples)
    print(f"✓ Dataset visualization complete. Output: {args.output}")
