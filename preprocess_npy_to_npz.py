"""
Preprocess traffic flow data (.npy) to model-compatible .npz format.

Usage:
    python preprocess_npy_to_npz.py \
        --data-dir <path/to/npy/files> \
        --output-dir kyl/tcfm/datasets/train \
        --image-size 256 \
        --split 0.8 \
        --sparse-ratio 0.05

This script:
1. Loads each .npy file as raw traffic flow data
2. Resizes to image_size x image_size
3. Normalizes to [0, 1] or [-1, 1]
4. Samples sparse observation points (e.g., sensor network)
5. Creates a mask for valid road regions
6. Saves as (target, sparse, mask) in .npz format
7. Splits into train/val by ratio
"""

import os
import argparse
import numpy as np
from pathlib import Path
from scipy.ndimage import zoom, gaussian_filter

GLOBAL_MAX = 3045.0

def resize_data(data: np.ndarray, size: int) -> np.ndarray:
    """Resize 2D traffic data to (size x size)."""
    if data.shape != (size, size):
        scale_factor = size / max(data.shape)
        data = zoom(data, scale_factor, order=1)  # bilinear interpolation
        # Crop or pad to exact size
        if data.shape[0] > size or data.shape[1] > size:
            data = data[:size, :size]
        else:
            pad_h = size - data.shape[0]
            pad_w = size - data.shape[1]
            data = np.pad(data, ((0, pad_h), (0, pad_w)), mode='constant')
    return data


def normalize_data(data: np.ndarray, method: str = "log") -> np.ndarray:
    """
    Log-Normalization: log(1 + x) / log(1 + max)
    将数据映射到 [0, 1]，但极大地拉伸低流量区域的对比度。
    """
    # Clip negative values to 0 (traffic flow cannot be negative)
    data = np.clip(data, 0.0, None)
    
    # 1. log1p 计算 log(1 + x)
    data_log = np.log1p(data)
    max_log = np.log1p(GLOBAL_MAX)
    
    # 2. 归一化到 [0, 1]
    data_norm = data_log / max_log
    
    return data_norm.astype(np.float32)




def create_mask(target: np.ndarray, threshold: float = 0.1) -> np.ndarray:
    """
    Create region mask (e.g., valid road area).
    Simple heuristic: regions with non-zero traffic are "valid roads".
    
    Args:
        target: full traffic density [H, W]
        threshold: values >= threshold are valid
    
    Returns:
        mask: [H, W] binary mask (1 = road, 0 = non-road)
    """
    mask = (target >= threshold).astype(np.float32)
    # Optionally smooth mask
    mask = gaussian_filter(mask, sigma=1.0)
    return mask


def preprocess_directory(
    data_dir: str,
    output_train: str,
    output_val: str,
    image_size: int,
    split_ratio: float = 0.8,
    sparse_ratio: float = 0.05,
    normalize_method: str = "minmax",
    use_train_val_split: bool = True
):
    """
    Process all .npy files in data_dir and save as .npz to train/val dirs.
    
    Args:
        use_train_val_split: If True, expects data_dir to contain 'train' and 'valid' subdirs.
                            If False, splits all .npy files by split_ratio.
    """
    data_dir = Path(data_dir)
    output_train = Path(output_train)
    output_val = Path(output_val)
    
    output_train.mkdir(parents=True, exist_ok=True)
    output_val.mkdir(parents=True, exist_ok=True)
    
    if use_train_val_split:
        # Read from train/ and valid/ subdirectories
        train_dir = data_dir / "train"
        valid_dir = data_dir / "valid"
        
        if not train_dir.exists():
            print(f"Train directory not found: {train_dir}")
            return
        if not valid_dir.exists():
            print(f"Valid directory not found: {valid_dir}")
            return
        
        # Only process Y.npy files
        train_files = sorted([f for f in train_dir.glob("*.npy") if f.name == "Y.npy"])
        val_files = sorted([f for f in valid_dir.glob("*.npy") if f.name == "Y.npy"])
        
        if not train_files and not val_files:
            print(f"No Y.npy files found in {train_dir} or {valid_dir}")
            return
        
        print(f"Found {len(train_files)} train Y.npy and {len(val_files)} valid Y.npy")
    else:
        # Split all .npy files by ratio
        npy_files = sorted(data_dir.glob("*.npy"))
        if not npy_files:
            print(f"No .npy files found in {data_dir}")
            return
        
        print(f"Found {len(npy_files)} .npy files")
        
        # Split into train/val
        n_train = int(len(npy_files) * split_ratio)
        train_files = npy_files[:n_train]
        val_files = npy_files[n_train:]
    
    print(f"Train: {len(train_files)}, Val: {len(val_files)}")
    
    def process_split(files, output_dir, split_name):
        for i, fpath in enumerate(files):
            print(f"  [{split_name}] {i+1}/{len(files)}: {fpath.name}")
            
            try:
                # Load raw data
                data = np.load(fpath)
                
                # Handle 4D data (N, C, H, W) - extract and process each sample
                if data.ndim == 4:
                    print(f"    Processing 4D data with shape {data.shape}")
                    N, C, H, W = data.shape
                    for n in range(N):
                        # Extract single sample, average over channels
                        sample = data[n]  # shape: (C, H, W)
                        sample = np.mean(sample, axis=0)  # shape: (H, W)
                        
                        # Resize
                        target = resize_data(sample, image_size)
                        
                        # Normalize
                        target = normalize_data(target, method=normalize_method)
                        
                        # Create mask for valid road regions
                        mask = create_mask(target, threshold=0.05)
                        
                        # Save as .npz with sample index
                        out_path = output_dir / f"{fpath.stem}_{n:04d}.npz"
                        np.savez(
                            out_path,
                            target=target,
                            mask=mask
                        )
                    print(f"    Saved {N} samples")
                
                # Handle 2D/3D data (original format)
                elif data.ndim == 3 and data.shape[2] == 1:
                    data = data[:, :, 0]
                    # Resize
                    target = resize_data(data, image_size)
                    
                    # Normalize
                    target = normalize_data(target, method=normalize_method)
                    
                    # Create mask for valid road regions
                    mask = create_mask(target, threshold=0.05)
                    
                    # Save as .npz
                    out_path = output_dir / f"{fpath.stem}.npz"
                    np.savez(
                        out_path,
                        target=target,
                        mask=mask
                    )
                    print(f"    Saved: {out_path}")
                    
                elif data.ndim == 2:
                    # Resize
                    target = resize_data(data, image_size)
                    
                    # Normalize
                    target = normalize_data(target, method=normalize_method)
                    
                    # Create mask for valid road regions
                    mask = create_mask(target, threshold=0.05)
                    
                    # Save as .npz
                    out_path = output_dir / f"{fpath.stem}.npz"
                    np.savez(
                        out_path,
                        target=target,
                        mask=mask
                    )
                    print(f"    Saved: {out_path}")
                else:
                    print(f"    Skipping: unexpected shape {data.shape}")
                
            except Exception as e:
                print(f"    Error: {e}")
    
    process_split(train_files, output_train, "train")
    process_split(val_files, output_val, "val")
    
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True, help="Path to directory with .npy files or directory containing 'train' and 'valid' subdirs")
    parser.add_argument("--output-train", type=str, default="kyl/tcfm/datasets/train", help="Train output dir")
    parser.add_argument("--output-val", type=str, default="kyl/tcfm/datasets/val", help="Val output dir")
    parser.add_argument("--image-size", type=int, default=256, help="Output image size")
    parser.add_argument("--split", type=float, default=0.8, help="Train/val split ratio (ignored if --use-train-val-split is set)")
    parser.add_argument("--normalize", type=str, default="minmax", choices=["minmax", "zscore"], help="Normalization method")
    parser.add_argument("--use-train-val-split", action="store_true", help="If set, expects data-dir to contain 'train' and 'valid' subdirectories")
    
    args = parser.parse_args()
    
    preprocess_directory(
        data_dir=args.data_dir,
        output_train=args.output_train,
        output_val=args.output_val,
        image_size=args.image_size,
        split_ratio=args.split,
        sparse_ratio=0.05,  # No longer used, kept for compatibility
        normalize_method=args.normalize,
        use_train_val_split=args.use_train_val_split
    )
