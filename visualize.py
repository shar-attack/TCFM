"""
Visualize CFM traffic flow generation with input conditions and output comparison.
Fixed: Correctly handles dynamic masking and passing sensor_mask to the sampler.
"""

import os
import argparse
import yaml
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter
import sys

# Ensure project root is on path so `kyl` package imports work
if '/home/kyle' not in sys.path:
    sys.path.insert(0, '/home/kyle')

from kyl.tcfm.models.unet import UNetVelocityMin
from kyl.tcfm.models.cfm import euler_sampler_min

# Log-normalization parameters (must match preprocess_npy_to_npz.py)
GLOBAL_MAX = 3045.0


def denormalize_log(data: np.ndarray) -> np.ndarray:
    """
    Inverse of log-normalization: exp(data * log(1 + max)) - 1
    Converts from [0, 1] normalized space back to original traffic flow values.
    """
    max_log = np.log1p(GLOBAL_MAX)
    data_log = data * max_log
    data_original = np.expm1(data_log)  # expm1(x) = exp(x) - 1
    return data_original


def to_np(x: torch.Tensor) -> np.ndarray:
    """Detach tensor to H×W numpy without per-image min-max."""
    x = x.detach().cpu().numpy()
    if x.ndim == 4:
        x = x[0, 0]  # (B, C, H, W) -> (H, W)
    elif x.ndim == 3:
        x = x[0]  # (C, H, W) -> (H, W) or (B, H, W) -> (H, W)
    # Ensure 2D
    while x.ndim > 2:
        x = x[0]
    return x


def generate_sensor_mask(target_shape, road_mask, mask_ratio, dilate_block=1):
    """
    Generate sensor mask globally based on full image dimensions.
    Args:
        target_shape: (H, W) or (C, H, W)
        road_mask: Ignored in this version (user requested global random).
        mask_ratio: Fraction of pixels to MASK (e.g. 0.85).
    """
    # 获取 H, W
    if len(target_shape) == 3:
        H, W = target_shape[-2:]
    else:
        H, W = target_shape

    total_pixels = H * W
    
    # sensor_ratio 是保留率 (例如 1 - 0.85 = 0.15)
    sensor_ratio = 1.0 - mask_ratio
    
    # 基于全图计算数量
    num_sensors = int(total_pixels * sensor_ratio)
    
    # 全局随机选择
    flat_indices = np.arange(total_pixels)
    chosen_indices = np.random.choice(flat_indices, size=num_sensors, replace=False)
    
    mask_flat = np.zeros(total_pixels, dtype=np.float32)
    mask_flat[chosen_indices] = 1.0
    sensor_mask = mask_flat.reshape(H, W)

    if dilate_block > 1:
        sensor_mask = maximum_filter(sensor_mask, size=dilate_block, mode='nearest')
        sensor_mask = (sensor_mask > 0.5).astype(np.float32)

    return sensor_mask


def save_visualization(
    sparse: np.ndarray,
    target: np.ndarray,
    generated: np.ndarray,
    output_dir: str,
    sample_name: str = "sample",
    vmin: float = 0.0,
    vmax: float = 1.0
):
    """
    使用 Viridis 配色方案的可视化函数。
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    main_cmap = "viridis" 

    # 1. 左上: Sparse (输入)
    ax = axes[0, 0]
    im = ax.imshow(sparse, cmap=main_cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title("Input Sparse Sensors", fontsize=12, fontweight="bold")
    ax.axis("off")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10) 

    # 2. 右上: Target (真实值)
    ax = axes[0, 1]
    im = ax.imshow(target, cmap=main_cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title("Ground Truth (Target)", fontsize=12, fontweight="bold")
    ax.axis("off")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)

    # 3. 左下: Generated (预测值)
    ax = axes[1, 0]
    im = ax.imshow(generated, cmap=main_cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title("Generated prediction", fontsize=12, fontweight="bold")
    ax.axis("off")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)
    
    # 4. 右下: Error Map (误差图)
    ax = axes[1, 1]
    error = np.abs(target - generated)
    im = ax.imshow(error, cmap="magma", vmin=0, vmax=vmax/2, interpolation="nearest")
    ax.set_title("Absolute Error", fontsize=12, fontweight="bold")
    ax.axis("off")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Error Magnitude", rotation=270, labelpad=15)
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{sample_name}_viridis_visualization.png")
    plt.tight_layout(pad=2.0)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved viridis visualization: {output_path}")
    return output_path


def load_dataset_sample(dataset_dir: str, idx: int, mask_ratio=None, road_mask=None, dilate_block: int = 1):
    """
    Load one real sample npz.
    Fixed: NOW RETURNS sensor_mask so the sampler knows which pixels are valid.
    """
    files = sorted([f for f in os.listdir(dataset_dir) if f.endswith('.npz')])
    if not files:
        raise RuntimeError(f"No npz files found in {dataset_dir}")
    idx = idx % len(files)
    path = os.path.join(dataset_dir, files[idx])
    data = np.load(path)
    target = data["target"]
    
    # Priority:
    # 1. mask_ratio argument (Override)
    # 2. 'sensor_mask' in file
    # 3. 'mask' in file (fallback, usually full road mask)
    
    if mask_ratio is not None:
        # 现场生成随机掩码
        sensor_mask = generate_sensor_mask(target.shape, road_mask, mask_ratio, dilate_block=dilate_block)
    else:
        # Try load from file
        sensor_mask = data.get("sensor_mask")
        if sensor_mask is None:
            # Fallback logic: If no sensor mask, generating one is safer than using full road mask for visualization
            print(f"Warning: 'sensor_mask' not found in {os.path.basename(path)}. Using default random mask (0.85 masked).")
            sensor_mask = generate_sensor_mask(target.shape, road_mask, mask_ratio=0.85, dilate_block=dilate_block)

    # Ensure shapes to C,H,W
    if sensor_mask.ndim == 2:
        sensor_mask = sensor_mask[None, ...]
    if target.ndim == 2:
        target = target[None, ...]

    # Broadcast mask to target channels then build sparse
    if sensor_mask.shape[0] == 1 and target.shape[0] > 1:
        mask_for_target = np.repeat(sensor_mask, target.shape[0], axis=0)
    elif sensor_mask.shape[0] == target.shape[0]:
        mask_for_target = sensor_mask
    else:
        raise RuntimeError(
            f"Mask shape {sensor_mask.shape} incompatible with target {target.shape} in {path}"
        )

    sparse = target * mask_for_target
    
    # [FIX] Return sensor_mask so we can pass it to the model!
    return sparse, target, sensor_mask, path


def generate_and_visualize(cfg_path: str, ckpt_path: str, output_dir: str, num_samples: int = 3, mask_ratio: float = None):
    """Generate multiple samples using real dataset sparse as condition."""
    
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    dcfg = cfg["data"]
    mcfg = cfg["model"]
    
    # Build model
    net = UNetVelocityMin(
        in_channels=dcfg["target_channels"],
        out_channels=dcfg["target_channels"],
        base_channels=mcfg["base_channels"],
        channel_mults=mcfg["channel_mults"],
        time_emb_dim=mcfg["time_emb_dim"],
        use_control_injection=mcfg["use_control_injection"],
        use_topology_guidance=mcfg.get("use_topology_guidance", False),
        road_mask_path=dcfg.get("road_mask_path")
    ).to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    net.load_state_dict(ckpt["net"])
    net.eval()
    
    B = 1
    target_channels = dcfg["target_channels"]
    dataset_dir = dcfg["val_dir"]
    road_mask = None
    
    # Load road mask for random generation
    road_path = dcfg.get("road_mask_path")
    if road_path and os.path.exists(road_path):
        road_mask = np.load(road_path)
        print(f"Loaded road mask {road_path} with shape {road_mask.shape}")
    else:
        print("Warning: road_mask_path missing; generating masks over full grid")
    
    # 如果用户没传 mask_ratio，默认给一个 0.85，确保能看到效果
    if mask_ratio is None:
        print("Info: No mask_ratio provided, defaulting to 0.85 (85% masked) for visualization.")
        mask_ratio = 0.85

    os.makedirs(output_dir, exist_ok=True)
    
    with torch.no_grad():
        for sample_id in range(num_samples):
            print(f"\n[Sample {sample_id + 1}/{num_samples}]")

            # [FIX] Now getting mask_np_c from function
            sparse_np_c, target_np_c, mask_np_c, src_path = load_dataset_sample(
                dataset_dir, sample_id, mask_ratio=mask_ratio, road_mask=road_mask
            )
            print(f"  using sample: {src_path}")

            # Torch tensors
            sparse = torch.from_numpy(sparse_np_c).to(device=device, dtype=torch.float32).unsqueeze(0)
            target = torch.from_numpy(target_np_c).to(device=device, dtype=torch.float32).unsqueeze(0)
            
            # [FIX] Create sensor_mask tensor from the actual mask we used
            sensor_mask = torch.from_numpy(mask_np_c).to(device=device, dtype=torch.float32).unsqueeze(0)

            # [FIX] Pass the correct sensor_mask to the sampler!
            # Old incorrect code: spatial_cond_mask = torch.ones_like(sparse)
            x0 = sparse.clone()
            x_pred = euler_sampler_min(net, x0, sparse, sensor_mask, steps=10)

            # Convert to numpy
            sparse_np = to_np(sparse)
            generated_np = to_np(x_pred)
            target_np = to_np(target)

            # Visualize (Raw [0,1] data)
            sparse_viz = np.clip(sparse_np, 0.0, 1.0)
            gen_viz = np.clip(generated_np, 0.0, 1.0)
            tgt_viz = np.clip(target_np, 0.0, 1.0)

            save_visualization(
                sparse_viz, tgt_viz, gen_viz,
                output_dir,
                sample_name=f"sample_{sample_id:03d}",
                vmin=0.0, vmax=1.0
            )
            
            # Save individual images
            Image.fromarray((sparse_viz * 255).astype(np.uint8)).save(
                os.path.join(output_dir, f"sample_{sample_id:03d}_sparse.png")
            )
            Image.fromarray((gen_viz * 255).astype(np.uint8)).save(
                os.path.join(output_dir, f"sample_{sample_id:03d}_generated.png")
            )
            Image.fromarray((tgt_viz * 255).astype(np.uint8)).save(
                os.path.join(output_dir, f"sample_{sample_id:03d}_target.png")
            )
    
    print(f"\n✓ All visualizations saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="kyl/tcfm/configs/min_raster.yaml")
    parser.add_argument("--ckpt", type=str, default="kyl/tcfm/outputs/min/min_epoch_1.pt")
    parser.add_argument("--output", type=str, default="kyl/tcfm/outputs/visualizations")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--mask-ratio", type=float, default=None, help="Override mask ratio (e.g., 0.85)")
    
    args = parser.parse_args()
    
    generate_and_visualize(
        args.config,
        args.ckpt,
        args.output,
        num_samples=args.samples,
        mask_ratio=args.mask_ratio
    )