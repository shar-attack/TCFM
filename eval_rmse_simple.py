"""
简单的 RMSE 评估脚本：在固定验证集上，计算不同 mask_ratio 下的模型性能。

策略：对验证集的每个样本，生成不同 mask_ratio 的掩码，计算 RMSE。
"""

import os
import argparse
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from scipy.ndimage import maximum_filter

# 确保可以导入模型
import sys
sys.path.insert(0, '/home/kyle')

from kyl.tcfm.models.unet import UNetVelocityMin
from kyl.tcfm.models.cfm import euler_sampler_min

# Log-normalization parameters (must match preprocess_npy_to_npz.py)
GLOBAL_MAX = 3045.0


def denormalize_log(data):
    """
    Inverse of log-normalization: exp(data * log(1 + max)) - 1
    Converts from [0, 1] normalized space back to original traffic flow values.
    Works with both numpy arrays and torch tensors.
    """
    max_log = np.log1p(GLOBAL_MAX)
    if isinstance(data, torch.Tensor):
        data_log = data * max_log
        data_original = torch.expm1(data_log)  # expm1(x) = exp(x) - 1
    else:
        data_log = data * max_log
        data_original = np.expm1(data_log)
    return data_original


def load_checkpoint(ckpt_path, device):
    """Load checkpoint and return model."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get('cfg', {})
    mcfg = cfg.get('model', {})
    dcfg = cfg.get('data', {})
    
    # Model input: 1 channel (target), spatial_cond is 2 channels (sparse + sensor_mask)
    in_channels = dcfg.get('target_channels', 1)
    road_mask_path = dcfg.get('road_mask_path', None)
    
    net = UNetVelocityMin(
        in_channels=in_channels,
        out_channels=in_channels,
        base_channels=mcfg.get('base_channels', 32),
        channel_mults=mcfg.get('channel_mults', [1, 2, 4]),
        time_emb_dim=mcfg.get('time_emb_dim', 128),
        use_control_injection=mcfg.get('use_control_injection', True),
        use_topology_guidance=mcfg.get('use_topology_guidance', False),
        road_mask_path=road_mask_path
    ).to(device)
    
    net.load_state_dict(ckpt["net"])
    net.eval()
    
    print(f"Loaded checkpoint from {ckpt_path}, in_channels={in_channels}, use_topology_guidance={mcfg.get('use_topology_guidance', False)}")
    return net, cfg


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

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    net, cfg = load_checkpoint(args.ckpt, device)
    
    # Load road mask
    road_mask = np.load(cfg['data']['road_mask_path'])
    print(f"Loaded road mask: {road_mask.shape}")
    
    # Load validation samples
    val_dir = cfg['data']['val_dir']
    val_files = sorted([f for f in os.listdir(val_dir) if f.endswith('.npz')])[:args.num_samples]
    print(f"Loaded {len(val_files)} validation samples")
    
    # Load normalization scale (CLI override > meta.json > default)
    import json
    if args.scale is not None:
        scale = args.scale
        print(f"Normalization scale overridden by CLI: {scale}")
    else:
        meta_path = os.path.join(val_dir, 'meta.json')
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            scale = meta.get('scale', 1.0)
            print(f"Normalization scale: {scale}")
        else:
            scale = 1.0
            print(f"Warning: meta.json not found at {meta_path}, using scale=1.0")
    
    # Evaluate at different mask_ratios
    mask_ratios = np.linspace(0.65, 0.85, args.num_ratios)
    rmse_values = []
    rmse_original_values = []
    
    for mask_ratio in mask_ratios:
        rmse_list = []
        rmse_original_list = []
        
        for sample_file in tqdm(val_files, desc=f"mask_ratio={mask_ratio:.3f}"):
            data = np.load(os.path.join(val_dir, sample_file), allow_pickle=True)
            target_np = data["target"]  # (H, W)
            H, W = target_np.shape
            
            target = torch.from_numpy(target_np).float().unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, H, W)
            
            # Generate sensor mask with this mask_ratio
            sensor_mask_np = generate_sensor_mask((H, W), road_mask, mask_ratio, dilate_block=1)
            sensor_mask = torch.from_numpy(sensor_mask_np).float().unsqueeze(0).unsqueeze(0).to(device)
            
            # Create sparse observations
            sparse = target * sensor_mask
            
            # Concatenate sparse + sensor_mask as input condition
            spatial_cond = torch.cat([sparse, sensor_mask], dim=1)  # (1, 2, H, W)
            
            # Run sampling
            try:
                with torch.no_grad():
                    # 建议：虽然 cfm.py 会忽略 x0，但为了逻辑清晰，还是传 sparse 进去
                    # x0 = torch.randn_like(target)  <-- 删掉这行
                    pred = euler_sampler_min(
                        net,
                        sparse,       # x0 = sparse
                        sparse,
                        sensor_mask,
                        steps=args.steps
                    )
            except Exception as e:
                print(f"  Sampling failed for {sample_file}: {e}")
                continue
            
            # Denormalize predictions and targets back to original space
            pred_original = denormalize_log(pred)
            target_original = denormalize_log(target)
            
            # --- 关键修改开始 ---
            # 1. 将 numpy 的 road_mask 转为 tensor
            if not isinstance(road_mask, torch.Tensor):
                road_mask_torch = torch.from_numpy(road_mask).float().to(device)
                if road_mask_torch.ndim == 2:
                    road_mask_torch = road_mask_torch.unsqueeze(0).unsqueeze(0)
            
            # 2. 计算真正的评测区域：(非传感器区域) AND (道路区域)
            # 这样我们就排除了背景对分数的干扰
            inpaint_mask = (1.0 - sensor_mask) * road_mask_torch
            # --------------------
            
            # Calculate error in ORIGINAL space
            error = (pred_original - target_original) ** 2 * inpaint_mask
            n_inpaint = (inpaint_mask > 0.5).sum().item()
            
            if n_inpaint > 0:
                # RMSE in original space (true traffic flow values)
                rmse_original = np.sqrt(error.sum().item() / n_inpaint)
                rmse_original_list.append(rmse_original)
                
                # Also track normalized RMSE for reference
                error_norm = (pred - target) ** 2 * inpaint_mask
                rmse_norm = np.sqrt(error_norm.sum().item() / n_inpaint)
                rmse_list.append(rmse_norm)
        
        avg_rmse_norm = np.mean(rmse_list) if rmse_list else float('inf')
        avg_rmse_original = np.mean(rmse_original_list) if rmse_original_list else float('inf')
        rmse_values.append(avg_rmse_norm)
        rmse_original_values.append(avg_rmse_original)
        print(f"  → mask_ratio={mask_ratio:.3f}: RMSE_original={avg_rmse_original:.4f} (normalized={avg_rmse_norm:.6f})")
    
    # Plot results (use original/denormalized RMSE)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(mask_ratios * 100, rmse_original_values, 'o-', linewidth=2, markersize=8, color='#1f77b4')
    ax.set_xlabel('Mask Ratio (%)', fontsize=12)
    ax.set_ylabel('RMSE (Inpaint Region, Original Space)', fontsize=12)
    ax.set_title(f'Model Performance vs Mask Ratio\n(Log-Normalized, GLOBAL_MAX={GLOBAL_MAX:.1f})', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Save figure
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'rmse_vs_mask_ratio.png'
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Plot saved to {output_path}")
    
    # Save data (both normalized and original)
    data_path = output_dir / 'rmse_data.npy'
    np.save(data_path, np.array([mask_ratios, rmse_values, rmse_original_values]))
    print(f"✓ Data saved to {data_path}")
    
    # Print summary
    print(f"\nRMSE Summary (Normalized Space [0,1]):")
    for mr, rmse in zip(mask_ratios, rmse_values):
        print(f"  mask_ratio={mr:.3f} ({100*mr:.0f}%): RMSE={rmse:.6f}")
    
    print(f"\nRMSE Summary (Original Space, GLOBAL_MAX={GLOBAL_MAX:.1f}):")
    for mr, rmse_orig in zip(mask_ratios, rmse_original_values):
        print(f"  mask_ratio={mr:.3f} ({100*mr:.0f}%): RMSE={rmse_orig:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to checkpoint file')
    parser.add_argument('--output', type=str, default='kyl/tcfm/outputs/eval',
                        help='Output directory for results')
    parser.add_argument('--num-samples', type=int, default=20,
                        help='Number of validation samples to use')
    parser.add_argument('--num-ratios', type=int, default=5,
                        help='Number of mask_ratio values to evaluate (65-85%)')
    parser.add_argument('--steps', type=int, default=50,
                        help='Number of sampling steps')
    parser.add_argument('--scale', type=float, default=None,
                        help='Override normalization scale (default: read from meta.json or 1.0)')
    
    args = parser.parse_args()
    main(args)
