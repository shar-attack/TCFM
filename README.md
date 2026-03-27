# Minimal Conditional Flow Matching for Traffic Raster

This minimalist setup uses:
- Inputs: sparse sensor map (Cs,H,W), road mask (1/0) (Cm,H,W)
- Target: traffic raster (C,H,W)
- Model: small U-Net velocity field with Control-like injection of spatial conditions
- Loss: CFM (rectified flow) + sparse consistency + non-road suppression
- Scripts: `train_min.py`, `sample_min.py`

Data format (.npz per sample):
- target: (C,H,W) or (H,W,C)
- sparse: (Cs,H,W) or (H,W,Cs), zeros where no sensor
- mask:   (1,H,W) or (H,W,1), 1 for road, 0 for nonroad

Quick start:
- Put training npz files in `data/train`, validation in `data/val`
- Edit `configs/min_raster.yaml` for image_size and channels
- Train: `python train_min.py --config configs/min_raster.yaml`
- Sample: `python sample_min.py --config configs/min_raster.yaml --ckpt outputs/min_epoch_5.pt --out outputs/min_sample.png`