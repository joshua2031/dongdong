"""Feature VarNet model package.

Only the shared-encoder/decoder Feature VarNet is exposed.  Feature-Image
VarNet and block-wise attention are intentionally not implemented.
"""


def add_model_args(parser):
    group = parser.add_argument_group("feature_varnet")
    group.add_argument(
        "--fv-cascades",
        dest="fv_cascades",
        type=int,
        default=12,
        help="Number of feature-space cascades",
    )
    group.add_argument(
        "--fv-feature-chans",
        dest="fv_feature_chans",
        type=int,
        default=32,
        help="Persistent feature-space width (paper: 32)",
    )
    group.add_argument(
        "--fv-unet-chans",
        dest="fv_unet_chans",
        type=int,
        default=32,
        help="Base width of each feature-domain U-Net (paper: 32)",
    )
    group.add_argument(
        "--fv-sens-chans",
        dest="fv_sens_chans",
        type=int,
        default=8,
        help="Base width of the sensitivity-map U-Net",
    )
    group.add_argument(
        "--fv-pools",
        dest="fv_pools",
        type=int,
        default=4,
        help="Pooling levels in feature-domain U-Nets",
    )
    group.add_argument(
        "--fv-sens-pools",
        dest="fv_sens_pools",
        type=int,
        default=4,
        help="Pooling levels in the sensitivity-map U-Net",
    )
    group.add_argument(
        "--fv-crop-size",
        dest="fv_crop_size",
        type=int,
        default=384,
        help="Square feature-processing and output crop size",
    )
    group.add_argument(
        "--fv-kspace-scale",
        dest="fv_kspace_scale",
        type=float,
        default=1e6,
        help="Numerical k-space scaling used by the authors' implementation",
    )
    group.add_argument(
        "--fv-no-extra-conv",
        dest="fv_no_extra_conv",
        action="store_true",
        help="Disable the extra feature convolution used every third cascade",
    )


def build_model(args):
    from .feature_varnet import build_feature_varnet_model

    return build_feature_varnet_model(args)
