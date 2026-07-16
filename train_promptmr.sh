# Fragmentation headroom for the 8GB GTX 1080 (harmless elsewhere).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python train.py \
  -b 1 \
  -e 15 \
  -l 0.0002 \
  --lr-scheduler 'cosine' \
  --min-lr 0.00005 \
  --warmup-epochs 3 \
  --warmup-start-lr 0.00005 \
  --max-grad-norm 0.1 \
  --weight-decay 0.0001 \
  --accum-steps 2 \
  --num-workers 4 \
  --resume \
  --no-val \
  -r 50 \
  -n 'promptmr_plus' \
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
  --aug-on \
  --aug-schedule 'exp' \
  --aug-strength 0.55 \
  --aug-exp-decay 5.0 \
  --aug-delay 0 \
  --full-ssim-weight 1.0 \
  --bbox-ssim-weight 1.0 \
  --l1-weight 0.05 \
  --bbox-l1-boost 3.0
