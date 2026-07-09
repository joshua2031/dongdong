def add_model_args(parser):
    group = parser.add_argument_group("e2e_varnet")
    group.add_argument(
        "--e2e-varnet-variant",
        dest="e2e_varnet_variant",
        type=str,
        default="moe_varnet",
        choices=["moe_varnet", "varnet"],
        help="E2E-VarNet variant",
    )
    group.add_argument("--cascade", type=int, default=1, help="Number of VarNet cascades (shared default for both experts)")
    group.add_argument("--chans", type=int, default=9, help="Number of channels for cascade U-Net (shared default)")
    group.add_argument("--sens_chans", type=int, default=4, help="Number of channels for sensitivity map U-Net")
    group.add_argument("--acc4-cascade", dest="acc4_cascade", type=int, default=None, help="Override cascade count for the acc4 expert (moe_varnet)")
    group.add_argument("--acc4-chans", dest="acc4_chans", type=int, default=None, help="Override cascade U-Net channels for the acc4 expert (moe_varnet)")
    group.add_argument("--acc8-cascade", dest="acc8_cascade", type=int, default=None, help="Override cascade count for the acc8 expert (moe_varnet)")
    group.add_argument("--acc8-chans", dest="acc8_chans", type=int, default=None, help="Override cascade U-Net channels for the acc8 expert (moe_varnet)")
    group.add_argument(
        "--moe-acc-threshold",
        type=float,
        default=6.0,
        help="Mask density threshold for routing acc4 vs acc8 experts",
    )
    group.add_argument(
        "--use-checkpoint",
        action="store_true",
        help="Use gradient checkpointing inside VarNet cascades to reduce VRAM",
    )


def build_model(args):
    from .varnet import build_varnet_model

    return build_varnet_model(
        model_type=getattr(args, "e2e_varnet_variant", "moe_varnet"),
        num_cascades=args.cascade,
        chans=args.chans,
        sens_chans=args.sens_chans,
        moe_acc_threshold=getattr(args, "moe_acc_threshold", 6.0),
        use_checkpoint=getattr(args, "use_checkpoint", False),
        acc4_num_cascades=getattr(args, "acc4_cascade", None),
        acc4_chans=getattr(args, "acc4_chans", None),
        acc8_num_cascades=getattr(args, "acc8_cascade", None),
        acc8_chans=getattr(args, "acc8_chans", None),
    )
