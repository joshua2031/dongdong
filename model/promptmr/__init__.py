"""PromptMR+ model package (adjacent-slice 2.5D unrolled recon).

Registered under ``--model promptmr``. All CLI flags are prefixed ``--pmr-*`` to
avoid colliding with e2e_varnet's flags (both models' ``add_model_args`` run on
the same parser). Gradient checkpointing reuses the shared ``--use-checkpoint``
flag defined by e2e_varnet.

RTX 1080 (8GB) defaults: 8 cascades, 3 adjacent slices, n_feat0=32, no history,
adaptive input on, channel attention OFF (no_use_ca), per-coil sensitivity maps.
"""


def add_model_args(parser):
    group = parser.add_argument_group("promptmr")
    group.add_argument("--pmr-cascades", dest="pmr_cascades", type=int, default=8,
                       help="Number of PromptMR unrolled cascades")
    group.add_argument("--pmr-adj-slices", dest="pmr_adj_slices", type=int, default=3,
                       help="Number of adjacent slices (2.5D, odd); center slice is the output")
    group.add_argument("--pmr-n-feat0", dest="pmr_n_feat0", type=int, default=32,
                       help="Base feature width of the cascade PromptUnet (feature/prompt dims scale from this)")
    group.add_argument("--pmr-n-history", dest="pmr_n_history", type=int, default=0,
                       help="History-feature aggregation depth (0 disables; memory-heavy)")
    group.add_argument("--pmr-n-buffer", dest="pmr_n_buffer", type=int, default=4,
                       help="Adaptive-input buffer channels (soft-DC). Ignored if --pmr-no-adaptive-input")
    group.add_argument("--pmr-sens-n-feat0", dest="pmr_sens_n_feat0", type=int, default=16,
                       help="Base feature width of the sensitivity-map PromptUnet")
    group.add_argument("--pmr-use-ca", dest="pmr_use_ca", action="store_true",
                       help="Re-enable channel attention (CAB CALayer). Default OFF (no_use_ca=True)")
    group.add_argument("--pmr-no-adaptive-input", dest="pmr_no_adaptive_input", action="store_true",
                       help="Disable the adaptive-input soft-DC buffer")
    group.add_argument("--pmr-no-sens-per-coil", dest="pmr_no_sens_per_coil", action="store_true",
                       help="Disable per-coil sensitivity estimation (uses more VRAM)")
    group.add_argument("--pmr-sens-checkpoint", dest="pmr_sens_checkpoint", action="store_true",
                       help="Gradient-checkpoint each coil's sensitivity-map forward so the BACKWARD "
                            "recompute holds one coil at a time (not all). Cuts the sens-net backward "
                            "peak on small GPUs; slight recompute cost. Training-only, output-identical.")
    group.add_argument(
        "--pmr-no-sens-outer-checkpoint",
        dest="pmr_no_sens_outer_checkpoint",
        action="store_true",
        help="Do not checkpoint the whole sensitivity network when --use-checkpoint is set. "
             "Use with --pmr-sens-checkpoint to retain low-memory per-chunk sensitivity "
             "checkpointing without the nested whole-network recomputation.",
    )
    group.add_argument("--pmr-sens-chunk", dest="pmr_sens_chunk", type=int, default=1,
                       help="Number of coils processed together by the sensitivity U-Net during training "
                            "(1=current lowest-memory path; try 2 for S12). Inference still batches all coils.")
    group.add_argument(
        "--pmr-uncheckpoint-last",
        dest="pmr_uncheckpoint_last",
        type=int,
        default=0,
        help="Keep the last N cascades uncheckpointed so their internal activations are saved "
             "instead of recomputed during backward. Faster but uses more VRAM; start with 1.",
    )
    group.add_argument("--pmr-learnable-prompt", dest="pmr_learnable_prompt", action="store_true",
                       help="Make the prompt banks learnable (default: frozen random, as in the paper)")


def build_model(args):
    from .promptmr import build_promptmr_model

    return build_promptmr_model(args)
