#!/bin/bash
# Training script with dynamic sensor mask generation

# Activate conda environment
conda activate dl

# Set project root
cd /home/kyle
export PYTHONPATH=/home/kyle:$PYTHONPATH

# Train with dynamic masking
python kyl/tcfm/train.py \
  --config kyl/tcfm/configs/dynamic_mask.yaml

# After training completes, you can visualize results with:
# python kyl/tcfm/visualize.py \
#   --config kyl/tcfm/configs/dynamic_mask.yaml \
#   --ckpt kyl/tcfm/outputs/dynamic_mask_run/min_epoch_20.pt \
#   --output kyl/tcfm/outputs/dynamic_mask_run/visualizations \
#   --samples 5
