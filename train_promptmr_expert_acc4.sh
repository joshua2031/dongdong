#!/usr/bin/env bash
set -euo pipefail

# Fork the completed epoch-30 8/32/12 base with model + AdamW moments +
# scheduler, then train on all acc4 train+val data for epochs 30..49. The
# global MRAugment curve started in the base and continues without a reset.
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
  --fork-from '../result/promptmr_c8f32s12_base/checkpoints/model.pt' \
  --fork-epoch 30 \
  -r 50 \
  -n 'promptmr_c8f32s12_acc4' \
  -t '../Data/train/' \
  -v '../Data/val/' \
  --data-acceleration 'acc4' \
  --aug-on \
  --aug-schedule 'exp' \
  --aug-schedule-epochs 50 \
  --aug-delay 0 \
  --aug-strength 0.5 \
  --aug-exp-decay 5.0 \
  --aug-bbox-retries 8 \
  --model 'promptmr' \
  --pmr-cascades 8 \
  --pmr-adj-slices 3 \
  --pmr-n-feat0 32 \
  --pmr-n-history 0 \
  --pmr-n-buffer 4 \
  --pmr-sens-n-feat0 12 \
  --pmr-sens-chunk 2 \
  --pmr-sens-checkpoint \
  --pmr-no-sens-outer-checkpoint \
  --pmr-uncheckpoint-last 5 \
  --use-checkpoint \
  --full-ssim-weight 1.0 \
  --bbox-ssim-weight 1.0 \
  --l1-weight 0.05 \
  --bbox-l1-boost 3.0
