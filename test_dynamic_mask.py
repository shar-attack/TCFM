"""
Test dynamic sensor mask generation in dataset.

This script loads a few samples with dynamic masking enabled and visualizes
the generated masks to verify they change per epoch and stay on roads.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from kyl.tcfm.data.dataset import TrafficRasterMinDataset


def test_dynamic_mask(
    data_dir: str,
    road_mask_path: str,
    output_dir: str = "./outputs/test_dynamic_mask",
    num_samples: int = 3,
    num_epochs: int = 2
):
    """Test dynamic mask generation across multiple epochs."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create dataset with dynamic masking
    dataset = TrafficRasterMinDataset(
        root_dir=data_dir,
        image_size=64,
        target_channels=1,
        sparse_channels=1,
        sensor_mask_channels=1,
        road_mask_path=road_mask_path,
        mask_ratio=0.95,  # Changed from sensor_ratio to mask_ratio (95% masked => 5% sensors)
        dynamic_mask=True,
        dilate_block=2
    )
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Road pixels available: {len(dataset.road_indices)}")
    
    # Test same sample across epochs
    sample_idx = 0
    
    for epoch in range(num_epochs):
        print(f"\n=== Epoch {epoch} ===")
        
        for i in range(num_samples):
            idx = (sample_idx + i) % len(dataset)
            batch = dataset[idx]
            
            target = batch["target"].numpy()[0]  # (H, W)
            sparse = batch["sparse"].numpy()[0]
            mask = batch["sensor_mask"].numpy()[0]
            
            print(f"Sample {idx}: mask sum = {mask.sum():.0f} pixels")
            
            # Visualize
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            
            # Target
            ax = axes[0]
            im = ax.imshow(target, cmap="seismic", interpolation="bilinear")
            ax.set_title(f"Target (Epoch {epoch}, Sample {idx})")
            ax.axis("off")
            plt.colorbar(im, ax=ax)
            
            # Sensor mask
            ax = axes[1]
            im = ax.imshow(mask, cmap="gray", interpolation="nearest")
            ax.set_title(f"Sensor Mask (dynamic)")
            ax.axis("off")
            plt.colorbar(im, ax=ax)
            
            # Sparse
            ax = axes[2]
            im = ax.imshow(sparse, cmap="seismic", interpolation="nearest")
            ax.set_title(f"Sparse Measurements")
            ax.axis("off")
            plt.colorbar(im, ax=ax)
            
            plt.tight_layout()
            out_path = os.path.join(output_dir, f"epoch{epoch}_sample{idx}.png")
            plt.savefig(out_path, dpi=100, bbox_inches="tight")
            plt.close()
            print(f"  Saved: {out_path}")
    
    print(f"\n✓ Test complete. Check {output_dir} for visualizations.")
    print("  Masks should differ across epochs for the same sample index.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="kyl/tcfm/datasets/train",
                        help="Dataset directory with .npz samples")
    parser.add_argument("--road-mask", type=str, default="kyl/tcfm/outputs/road_union_t0_thresh1e-3/road_union.npy",
                        help="Path to global road mask (road_union.npy)")
    parser.add_argument("--output", type=str, default="kyl/tcfm/outputs/test_dynamic_mask",
                        help="Output directory")
    parser.add_argument("--samples", type=int, default=3,
                        help="Number of samples per epoch")
    parser.add_argument("--epochs", type=int, default=2,
                        help="Number of epochs to test")
    
    args = parser.parse_args()
    
    test_dynamic_mask(
        data_dir=args.data_dir,
        road_mask_path=args.road_mask,
        output_dir=args.output,
        num_samples=args.samples,
        num_epochs=args.epochs
    )
