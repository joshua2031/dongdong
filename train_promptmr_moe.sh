#!/usr/bin/env bash
set -euo pipefail

# One-GPU sequential MoE workflow.  Re-running this script is safe: every phase
# uses --resume, and a new expert uses --fork-from only until it has model.pt.
bash train_base.sh
bash train_promptmr_expert_acc4.sh
bash train_promptmr_expert_acc8.sh

python package_promptmr_moe.py \
  --acc4-checkpoint '../result/promptmr_c8f48s12_acc4/checkpoints/best_model.pt' \
  --acc8-checkpoint '../result/promptmr_c8f48s12_acc8/checkpoints/best_model.pt' \
  --output '../result/promptmr_c8f48s12_moe/checkpoints/best_model.pt'
