#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Paper-scale Feature VarNet: feature-space cascades only, shared 5x5
# encoder/decoder, and no block-wise attention.
python train.py \
  -b 1 \
  -e 50 \
  -l 0.0002 \
  --lr-scheduler 'cosine' \
  --min-lr 0.00001 \
  --warmup-epochs 5 \
  --warmup-start-lr 0.00001 \
  --max-grad-norm 1.0 \
  --weight-decay 0.0001 \
  --accum-steps 2 \
  --num-workers 4 \
  --resume \
  -r 50 \
  -n 'feature_varnet_val50' \
  -t '../Data/train/' \
  -v '../Data/val/' \
  --model 'feature_varnet' \
  --fv-cascades 12 \
  --fv-feature-chans 32 \
  --fv-unet-chans 32 \
  --fv-sens-chans 8 \
  --fv-pools 4 \
  --fv-sens-pools 4 \
  --fv-crop-size 384 \
  --use-checkpoint \
  --full-ssim-weight 1.0 \
  --bbox-ssim-weight 1.25 \
  --l1-weight 0.05 \
  --bbox-l1-boost 3.0
