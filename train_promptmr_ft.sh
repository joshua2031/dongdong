#!/usr/bin/env bash
set -euo pipefail

# Fragmentation headroom for the 8GB GTX 1080 (harmless elsewhere).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# First run:
#   Initialise weights from promptmr_base, but start with a fresh optimizer and
#   a new 15-epoch low-LR cosine schedule.
#
# Restart after interruption:
#   --resume takes precedence once promptmr_base_ft/checkpoints/model.pt exists,
#   so training continues from the fine-tuning checkpoint instead of
#   reinitialising from promptmr_base.
python train.py \
  -b 1 \
  -e 15 \
  -l 0.0001 \
  --lr-scheduler 'cosine' \
  --min-lr 0.00003 \
  --max-grad-norm 0.1 \
  --weight-decay 0.0001 \
  --accum-steps 2 \
  --num-workers 4 \
  --resume \
  --init-from '../result/promptmr_base/checkpoints/best_model.pt' \
  --no-val \
  -r 50 \
  -n 'promptmr_base_ft' \
  -t '../Data/train/' \
  -v '../Data/val/' \
  --model 'promptmr' \
  --pmr-cascades 10 \
  --pmr-adj-slices 3 \
  --pmr-n-feat0 48 \
  --pmr-n-history 0 \
  --pmr-n-buffer 4 \
  --pmr-sens-n-feat0 24 \
  --pmr-sens-checkpoint \
  --use-checkpoint \
  --full-ssim-weight 1.0 \
  --bbox-ssim-weight 1.0 \
  --l1-weight 0.05 \
  --bbox-l1-boost 3.0
