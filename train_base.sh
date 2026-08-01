#!/usr/bin/env bash
set -euo pipefail

# Shared base: fold train+val together for both accelerations, train through
# epoch 29, then stop cleanly at completed epoch 30. The LR scheduler keeps a
# 50-epoch horizon so acc4/acc8 experts can continue epochs 30..49.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED=430
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python train.py \
  -b 1 \
  -e 30 \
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
  -r 50 \
  -n 'promptmr_c8f48s12_base' \
  -t '../Data/train/' \
  -v '../Data/val/' \
  --data-acceleration 'all' \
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
