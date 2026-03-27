import os
import argparse
import yaml
import torch
import numpy as np
from PIL import Image

from kyl.tcfm.models.unet import UNetVelocityMin
from kyl.tcfm.models.cfm import euler_sampler_min

def tensor_to_png(x: torch.Tensor, path: str):
    x = x[0, 0].detach().cpu().numpy()
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    img = (x * 255).astype(np.uint8)
    Image.fromarray(img).save(path)

def main(cfg_path: str, ckpt_path: str, out_path: str):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dcfg = cfg["data"]; mcfg = cfg["model"]; fcfg = cfg["flow"]

    net = UNetVelocityMin(in_channels=dcfg["target_channels"], out_channels=dcfg["target_channels"],
                          base_channels=mcfg["base_channels"], channel_mults=mcfg["channel_mults"],
                          time_emb_dim=mcfg["time_emb_dim"], use_control_injection=mcfg["use_control_injection"]).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    net.load_state_dict(ckpt["net"])

    B = 1; H = W = dcfg["image_size"]
    target_channels = dcfg["target_channels"]
    sparse_channels = dcfg["sparse_channels"]

    # Build a demo sparse sensor map (replace with your real inputs)
    sparse = torch.zeros((B, sparse_channels, H, W), device=device)
    for _ in range(8):
        y, x = np.random.randint(0, H), np.random.randint(0, W)
        sparse[:, :, y, x] = torch.rand((B, sparse_channels), device=device)

    # Spatial condition: concatenate sparse and sensor_mask (inpainting guidance)
    spatial_cond_sparse = sparse
    spatial_cond_mask = torch.ones_like(sparse)  # All locations are "known" in demo
    x = euler_sampler_min(net, x0, spatial_cond_sparse, spatial_cond_mask, steps=fcfg["ode_steps"])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tensor_to_png(x, out_path)
    print(f"Saved minimal sample to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/min_raster.yaml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, default="./outputs/min_sample.png")
    args = parser.parse_args()
    main(args.config, args.ckpt, args.out)