"""
Convert Chengdu traffic dataset (X.npy, Y.npy, ext.npy) to model-compatible .npz format.

Dataset Structure:
- X.npy: shape (2016, 2, 16, 16)
  → Input sparse observations from traffic sensors
  → 2016 samples, 2 time steps, 16×16 grid
  
- Y.npy: shape (2016, 2, 64, 64)
  → Target traffic flow prediction at high resolution
  → 2016 samples, 2 time steps, 64×64 grid
  
- ext.npy: shape (2016, 5)
  → External features (temporal, weather, etc.)
  → Used as control/contextual information
  
# Mapping to model format:
# - target: Use Y (high-res traffic flow) as target (64×64)
# - sparse: Apply a generated sensor_mask onto target (mask * Y), sparse measurements at sensor locations
# - sensor_mask: Binary mask on 64×64 grid, 1 at sensor locations (on roads), 0 elsewhere (inpainting task)
"""

import os
import argparse
import numpy as np
from pathlib import Path
from scipy.ndimage import zoom, maximum_filter
import json


def upsample_mask_nn(mask_16: np.ndarray, target_size: int = 64) -> np.ndarray:
    """
    Upsample a 16×16 boolean mask to target resolution using nearest-neighbor.
    """
    scale_factor = target_size / mask_16.shape[0]
    up = zoom(mask_16.astype(np.float32), scale_factor, order=0)
    return (up > 0.5).astype(np.float32)


def make_road_mask(y_agg: np.ndarray, thresh: float = 1e-4) -> np.ndarray:
    """Create road mask from target flow at 64×64 resolution.
    
    Road is defined as regions with non-zero traffic flow.
    Returns binary mask (1=road, 0=non-road).
    """
    road64 = (np.abs(y_agg) > thresh).astype(np.float32)
    return road64


def dilate_mask(mask: np.ndarray, block: int = 2) -> np.ndarray:
    """Dilate binary mask so each sensor covers a block×block patch."""
    return (maximum_filter(mask, size=block, mode="nearest") > 0.5).astype(np.float32)


# Note: mask removed; model conditions only on sparse


def process_chengdu_dataset(
    data_dir: str,
    output_train: str,
    output_val: str,
    split_ratio: float = 0.8,
    use_temporal_avg: bool = True,
    time_index: int = 1,
    normalize: str = "p99",
    mask_ratio: float = 0.65,
    dilate_block: int = 1,
):
    """
    Convert Chengdu traffic data to .npz format.
    
    Args:
        data_dir: Path to directory containing X.npy, Y.npy, ext.npy
        output_train: Output directory for training samples
        output_val: Output directory for validation samples
        split_ratio: Train/val split ratio
        use_temporal_avg: Whether to average across time dimension
        mask_ratio: Fraction of GLOBAL pixels (H×W) WITHOUT sensors on roads (default 0.65 = 65% masked)
        dilate_block: Dilation block size for sensor footprint (default 1 = single pixel)
    """
    data_dir = Path(data_dir)
    output_train = Path(output_train)
    output_val = Path(output_val)
    
    output_train.mkdir(parents=True, exist_ok=True)
    output_val.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    # X is present but not used for mask/sparse creation per requirement
    _ = np.load(data_dir / "X.npy")  # (N, 2, 16, 16)
    Y = np.load(data_dir / "Y.npy")  # (N, 2, 64, 64)
    ext = np.load(data_dir / "ext.npy")  # (2016, 5)
    
    n_samples = Y.shape[0]
    print(f"Loaded {n_samples} samples")

    # Determine normalization scale
    if use_temporal_avg:
        Y_sel = np.mean(Y, axis=1)  # (N, 64, 64)
    else:
        ti = int(time_index)
        Y_sel = Y[:, ti]  # (N, 64, 64)

    if normalize == "p99":
        flat = np.abs(Y_sel).ravel()
        scale = float(np.percentile(flat, 99.0))
        if scale <= 1e-6:
            scale = 1.0
        print(f"Normalization: p99 abs(Y) scale = {scale:.4f}")
    elif normalize == "none":
        scale = 1.0
        print("Normalization: none (scale=1)")
    else:
        raise ValueError(f"Unsupported normalize option: {normalize}")
    
    # Split into train/val
    n_train = int(n_samples * split_ratio)
    train_indices = np.arange(n_train)
    val_indices = np.arange(n_train, n_samples)
    
    print(f"Train: {len(train_indices)}, Val: {len(val_indices)}")
    
    def process_split(indices, output_dir, split_name):
        for idx, sample_id in enumerate(indices):
            if idx % 100 == 0:
                print(f"  [{split_name}] {idx+1}/{len(indices)}")
            
            # Extract sample
            y_sample = Y[sample_id]  # (2, 64, 64)
            ext_sample = ext[sample_id]  # (5,)
            
            # Aggregate across time dimension or select a single timestep
            if use_temporal_avg:
                y_agg = np.mean(y_sample, axis=0)  # (64, 64)
            else:
                # Use specified timestep (0 or 1)
                ti = int(time_index)
                if ti not in (0, 1):
                    raise ValueError(f"time_index must be 0 or 1, got {ti}")
                y_agg = y_sample[ti]
            
            # Create arrays for model
            target = (y_agg.astype(np.float32)) / scale  # (64, 64), normalized

            # Road mask at 64×64 resolution
            road64 = make_road_mask(y_agg)

            # Sample sensor presence directly at 64×64 on roads only
            road_indices = np.argwhere(road64 > 0.5)
            if road_indices.size == 0:
                # Fallback: single center sensor if no road detected
                sensor_mask = np.zeros_like(target, dtype=np.float32)
                sensor_mask[target.shape[0] // 2, target.shape[1] // 2] = 1.0
            else:
                # sensor_ratio is now defined as fraction of GLOBAL pixels (H×W)
                H, W = target.shape
                target_sensors = max(1, int((H * W) * sensor_ratio))
                n_sensors = min(target_sensors, len(road_indices))
                chosen = road_indices[np.random.choice(len(road_indices), size=n_sensors, replace=False)]
                sensor_mask = np.zeros_like(target, dtype=np.float32)
                for y_idx, x_idx in chosen:
                    sensor_mask[y_idx, x_idx] = 1.0

            # Dilate sensor mask to sensor footprint (block×block)
            sensor_mask = dilate_mask(sensor_mask, block=dilate_block)

            # Sparse observations: target values at sensor locations, 0 elsewhere (inpainting task)
            sparse = target * sensor_mask
            
            # Save as .npz
            out_path = output_dir / f"sample_{sample_id:05d}.npz"
            np.savez(
                out_path,
                target=target,
                sparse=sparse,
                sensor_mask=sensor_mask
            )
    
    process_split(train_indices, output_train, "train")
    process_split(val_indices, output_val, "val")
    
    # Save meta
    meta = {
        "normalize": normalize,
        "scale": scale,
        "use_temporal_avg": use_temporal_avg,
        "time_index": time_index,
        "split_ratio": split_ratio,
    }
    with open(output_train / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    with open(output_val / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("Done!")
    print(f"Train samples: {len(list(output_train.glob('*.npz')))}")
    print(f"Val samples: {len(list(output_val.glob('*.npz')))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Path to directory with X.npy, Y.npy, ext.npy")
    parser.add_argument("--output-train", type=str, default="kyl/tcfm/datasets/train",
                        help="Train output dir")
    parser.add_argument("--output-val", type=str, default="kyl/tcfm/datasets/val",
                        help="Val output dir")
    parser.add_argument("--split", type=float, default=0.8,
                        help="Train/val split ratio")
    parser.add_argument("--temporal-avg", action="store_true", default=False,
                        help="Average across time dimension (default: False)")
    parser.add_argument("--time-index", type=int, default=1, choices=[0,1],
                        help="Time index to use when not averaging (default: 1)")
    parser.add_argument("--normalize", type=str, default="p99", choices=["none","p99"],
                        help="Normalization strategy: none or p99 (default: p99)")
    parser.add_argument("--mask-ratio", type=float, default=0.65,
                        help="Fraction of global pixels (H×W) WITHOUT sensors (default: 0.65 = 65% masked)")
    parser.add_argument("--dilate-block", type=int, default=1,
                        help="Dilation block size for sensor footprint (default: 1)")
    
    args = parser.parse_args()
    
    process_chengdu_dataset(
        data_dir=args.data_dir,
        output_train=args.output_train,
        output_val=args.output_val,
        split_ratio=args.split,
        use_temporal_avg=args.temporal_avg,
        time_index=args.time_index,
        normalize=args.normalize,
        mask_ratio=args.mask_ratio,
        dilate_block=args.dilate_block,
    )
