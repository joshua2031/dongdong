#!/usr/bin/env bash
set -euo pipefail

# Fork the completed epoch-30 base with model + AdamW moments + scheduler, then
# train on all acc4 train+val data for epochs 30..49. delay=29 makes exp
# MRAugment non-zero from the first expert epoch while retaining a gradual ramp.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=430
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python train.py \
  -b 1 \
  -e 50 \
  -l 0.0002 \
  --lr-scheduler 'cosine' \
  --lr-scheduler-epochs 50 \
  --min-lr 0.00005 \
  --warmup-epochs 10 \
  --warmup-start-lr 0.00005 \
  --max-grad-norm 0.1 \
  --weight-decay 0.0001 \
  --accum-steps 2 \
  --num-workers 4 \
  --seed 430 \
  --resume \
  --no-val \
  --fork-from '../result/promptmr_c8f48s12_base/checkpoints/model.pt' \
  --fork-epoch 30 \
  -r 50 \
  -n 'promptmr_c8f48s12_acc4' \
  -t '../Data/train/' \
  -v '../Data/val/' \
  --data-acceleration 'acc4' \
  --aug-on \
  --aug-schedule 'exp' \
  --aug-delay 29 \
  --aug-strength 0.55 \
  --aug-exp-decay 5.0 \
  --aug-bbox-retries 8 \
  --model 'promptmr' \
  --pmr-cascades 8 \
  --pmr-adj-slices 3 \
  --pmr-n-feat0 48 \
  --pmr-n-history 0 \
  --pmr-n-buffer 4 \
  --pmr-sens-n-feat0 12 \
  --pmr-sens-chunk 2 \
  --pmr-sens-checkpoint \
  --pmr-no-sens-outer-checkpoint \
  --pmr-uncheckpoint-last 1 \
  --use-checkpoint \
  --full-ssim-weight 1.0 \
  --bbox-ssim-weight 1.0 \
  --l1-weight 0.05 \
  --bbox-l1-boost 3.0
