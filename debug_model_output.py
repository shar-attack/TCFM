
import torch
import torch.nn as nn
import numpy as np
import yaml
import sys
import os

# Ensure project root is on path
if '/home/kyle' not in sys.path:
    sys.path.insert(0, '/home/kyle')

from kyl.tcfm.models.unet import UNetVelocityMin
from kyl.tcfm.visualize import generate_sensor_mask

def debug_model():
    # 1. Config & Paths
    config_path = "kyl/tcfm/configs/dynamic_mask.yaml"
    ckpt_path = "kyl/tcfm/outputs/dynamic_mask_run/min_epoch_200.pt"
    
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        return

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    
    dcfg = cfg["data"]
    mcfg = cfg["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 2. Build Model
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

    # 3. Load Checkpoint
    try:
        checkpoint = torch.load(ckpt_path, map_location=device)
        net.load_state_dict(checkpoint["net"])
        print("Checkpoint loaded successfully.")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    net.eval()

    # 4. Construct Dummy Input
    B, C, H, W = 1, 1, 64, 64
    
    # Random target (proxy for real data)
    target = torch.rand(B, C, H, W).to(device)
    
    # 85% mask (mostly 0)
    sensor_mask_np = generate_sensor_mask((H, W), None, mask_ratio=0.85)
    sensor_mask = torch.from_numpy(sensor_mask_np).view(1, 1, H, W).to(device)
    
    sparse = target * sensor_mask
    
    # Initial state x = sparse
    x = sparse.clone()
    
    # Timestep t = 0.5
    t = torch.tensor([0.5]).to(device)
    
    # Conditional Input
    spatial_cond = torch.cat([sparse, sensor_mask], dim=1) # (B, 2, H, W)

    # 5. Run Forward Pass
    with torch.no_grad():
        v_pred = net(x, t, spatial_cond)
    
    # 6. Analyze Output
    v_pred_np = v_pred.cpu().numpy()
    
    print("\n--- Model Output Statistics (v_pred) ---")
    print(f"Min: {v_pred_np.min():.6f}")
    print(f"Max: {v_pred_np.max():.6f}")
    print(f"Mean: {v_pred_np.mean():.6f}")
    print(f"Std: {v_pred_np.std():.6f}")
    
    # Check if masked region (sensor_mask == 0) has non-zero predictions
    mask_bool = sensor_mask.cpu().numpy().astype(bool)
    missing_region = v_pred_np[~mask_bool]
    
    print("\n--- Missing Region Predictions ---")
    print(f"Missing Min: {missing_region.min():.6f}")
    print(f"Missing Max: {missing_region.max():.6f}")
    print(f"Missing Mean: {missing_region.mean():.6f}")
    print(f"Missing Abs Mean: {np.abs(missing_region).mean():.6f}")
    
    if np.abs(missing_region).mean() < 1e-5:
        print("\n[CONCLUSION] Model is outputting zeros in missing regions. It failed to learn.")
    else:
        print("\n[CONCLUSION] Model is predicting non-zero values. The visualization or sampler might be the issue.")

    # 7. Check Weights
    print("\n--- Weight Statistics ---")
    total_params = 0
    zero_params = 0
    for name, param in net.named_parameters():
        total_params += param.numel()
        if torch.all(param == 0):
            print(f"Layer {name} is all zeros!")
            zero_params += param.numel()
    
    print(f"Total Params: {total_params}")
    if zero_params > 0:
        print(f"Zero Params: {zero_params}")
    else:
        print("No layers are completely zero.")

if __name__ == "__main__":
    debug_model()
