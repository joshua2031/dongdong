# Base model: NO MRAugment, validation held-out (val curve for saturation),
# cosine over 50 epochs. best_model.pt = best val score. Its checkpoint is the
# starting point for the MoE acc4/acc8 fine-tunes (--init-from later).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python train.py \
  -b 1 \
  -e 50 \
  -l 0.0002 \
  --lr-scheduler 'cosine' \
  --min-lr 0.00005 \
  --warmup-epochs 5 \
  --warmup-start-lr 0.00005 \
  --max-grad-norm 0.1 \
  --weight-decay 0.0001 \
  --accum-steps 2 \
  --num-workers 4 \
  --resume \
  -r 50 \
  -n 'promptmr_base' \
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
