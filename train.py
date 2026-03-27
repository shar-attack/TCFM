import os
import argparse
import yaml
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from datetime import datetime

from kyl.tcfm.data.dataset import TrafficRasterMinDataset
from kyl.tcfm.models.unet import UNetVelocityMin
from kyl.tcfm.models.cfm import CFMMin

def setup_device_precision(precision: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = precision == "fp16"
    dtype = torch.float16 if amp else torch.float32
    return device, amp, dtype

def main(cfg_path: str):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    device, use_amp, amp_dtype = setup_device_precision(cfg.get("precision","fp16"))
    torch.manual_seed(cfg.get("seed",42))

    dcfg = cfg["data"]; mcfg = cfg["model"]; ocfg = cfg["optim"]; lcfg = cfg["logging"]

    # Dataset with dynamic sensor mask generation to prevent overfitting
    train_ds = TrafficRasterMinDataset(
        dcfg["train_dir"], 
        dcfg["image_size"],
        dcfg["target_channels"], 
        dcfg["sparse_channels"], 
        dcfg.get("sensor_mask_channels", 1),
        road_mask_path=dcfg.get("road_mask_path", None),
        mask_ratio=dcfg.get("mask_ratio", 0.65),
        dynamic_mask=dcfg.get("dynamic_mask", True),
        dilate_block=dcfg.get("dilate_block", 2)
    )
    val_ds = TrafficRasterMinDataset(
        dcfg["val_dir"], 
        dcfg["image_size"],
        dcfg["target_channels"], 
        dcfg["sparse_channels"], 
        dcfg.get("sensor_mask_channels", 1),
        road_mask_path=dcfg.get("road_mask_path", None),
        mask_ratio=dcfg.get("mask_ratio", 0.65),
        dynamic_mask=dcfg.get("val_dynamic_mask", False),  # Fixed mask for validation reproducibility
        dilate_block=dcfg.get("dilate_block", 2)
    )
    train_loader = DataLoader(train_ds, batch_size=dcfg["batch_size"], shuffle=True,
                              num_workers=dcfg["num_workers"], pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=dcfg["batch_size"], shuffle=False,
                            num_workers=dcfg["num_workers"], pin_memory=True)

    net = UNetVelocityMin(in_channels=dcfg["target_channels"], out_channels=dcfg["target_channels"],
                          base_channels=mcfg["base_channels"], channel_mults=mcfg["channel_mults"],
                          time_emb_dim=mcfg["time_emb_dim"], use_control_injection=mcfg["use_control_injection"],
                          use_topology_guidance=mcfg.get("use_topology_guidance", False),
                          road_mask_path=dcfg.get("road_mask_path", None)).to(device)
    model = CFMMin(net).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=ocfg["lr"], weight_decay=ocfg["weight_decay"],
                              betas=tuple(ocfg["betas"]))
    scheduler = StepLR(optim, step_size=ocfg.get("lr_step", 5), gamma=ocfg.get("lr_gamma", 0.5))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    os.makedirs(cfg["output_dir"], exist_ok=True)

    global_step = 0
    print(f"Start training... Total steps: {len(train_loader) * ocfg['epochs']}")
    
    for epoch in range(1, ocfg["epochs"]+1):
        net.train()
        for batch_idx, batch in enumerate(train_loader):
            target = batch["target"].to(device).to(dtype=amp_dtype)
            sparse = batch["sparse"].to(device).to(dtype=amp_dtype)
            sensor_mask = batch["sensor_mask"].to(device).to(dtype=amp_dtype)
            
            # DEBUG: Check input data statistics once at the start
            if global_step == 0:
                print(f"[DEBUG] Target min/max: {target.min():.4f}/{target.max():.4f}")
                print(f"[DEBUG] Sparse min/max: {sparse.min():.4f}/{sparse.max():.4f}")
                print(f"[DEBUG] Sparse != 0 count: {(sparse != 0).sum().item()} / {sparse.numel()}")
                print(f"[DEBUG] Sensor Mask sum: {sensor_mask.sum().item()} / {sensor_mask.numel()}")

            with torch.amp.autocast('cuda', enabled=use_amp):
                loss, logs = model(target, sparse, sensor_mask)

            optim.zero_grad()
            scaler.scale(loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), ocfg["grad_clip_norm"])
            scaler.step(optim)
            scaler.update()

            if global_step % lcfg["log_every"] == 0:
                    print(f"[{datetime.now().isoformat()}] epoch {epoch} step {global_step} "
                      f"total {logs['total']:.4f} cfm {logs['cfm']:.4f} sparse {logs['sparse']:.4f} lr {optim.param_groups[0]['lr']:.2e}")
            global_step += 1

        scheduler.step()

        if epoch % lcfg["save_every"] == 0:
            ckpt = {
                "net": net.state_dict(),
                "cfg": cfg,
            }
            path = os.path.join(cfg["output_dir"], f"min_epoch_{epoch}.pt")
            torch.save(ckpt, path)
            print(f"Saved {path}")

    # quick val
    net.eval()
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            target = batch["target"].to(device).to(dtype=amp_dtype)
            sparse = batch["sparse"].to(device).to(dtype=amp_dtype)
            sensor_mask = batch["sensor_mask"].to(device).to(dtype=amp_dtype)
            loss, logs = model(target, sparse, sensor_mask)
            if i % 100 == 0:
                print(f"[VAL] step {i} total {logs['total']:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/min_raster.yaml")
    args = parser.parse_args()
    main(args.config)