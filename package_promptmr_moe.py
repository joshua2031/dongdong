"""Bundle two trained PromptMR acceleration experts for the fixed evaluator."""

import argparse
from pathlib import Path

import torch

from model.promptmr.moe import FORMAT

ARCH_KEYS = (
    "model",
    "pmr_cascades",
    "pmr_adj_slices",
    "pmr_n_feat0",
    "pmr_n_history",
    "pmr_n_buffer",
    "pmr_sens_n_feat0",
    "pmr_use_ca",
    "pmr_no_adaptive_input",
    "pmr_learnable_prompt",
)


def _load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "model" not in checkpoint or "args" not in checkpoint:
        raise ValueError(f"{path} is not a full training checkpoint")
    return checkpoint


def _architecture(args):
    return {key: getattr(args, key, None) for key in ARCH_KEYS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acc4-checkpoint", type=Path, required=True)
    parser.add_argument("--acc8-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    acc4 = _load(args.acc4_checkpoint)
    acc8 = _load(args.acc8_checkpoint)
    arch4 = _architecture(acc4["args"])
    arch8 = _architecture(acc8["args"])
    if arch4 != arch8:
        raise ValueError(f"PromptMR expert architectures differ: acc4={arch4}, acc8={arch8}")

    bundle = {
        "format": FORMAT,
        "args": acc4["args"],
        "acc4_model": acc4["model"],
        "acc8_model": acc8["model"],
        "acc4_best_score": acc4.get("best_score"),
        "acc8_best_score": acc8.get("best_score"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.output)
    print(f"Saved {FORMAT} bundle to {args.output}")


if __name__ == "__main__":
    main()
