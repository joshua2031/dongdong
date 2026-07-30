"""Feature VarNet without block-wise attention or image-space cascades.

Adapted from the authors' MIT-licensed fastMRI implementation of
``FeatureVarNet_sh_w``:
https://github.com/facebookresearch/fastMRI/tree/main/fastmri_examples/feature_varnet

The model keeps a high-dimensional feature tensor across every unrolled
cascade.  A shared 5x5 encoder maps the two-channel SENSE image to feature
space, a shared 5x5 decoder maps features back to the two-channel image, and
data consistency is decoded to k-space then encoded back into feature space.

This module intentionally implements only Feature VarNet.  It has no
Feature-Image VarNet image cascades and no block-wise self-attention module.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import fastmri
from model.e2e_varnet.varnet import SensitivityModel, run_checkpointed

from .unet import FeatureUnet


def complex_to_chan_dim(x: torch.Tensor) -> torch.Tensor:
    batch, coils, height, width, complex_dim = x.shape
    if coils != 1 or complex_dim != 2:
        raise ValueError(
            "Expected a single complex image with shape (B, 1, H, W, 2), "
            f"got {tuple(x.shape)}"
        )
    return x.permute(0, 4, 1, 2, 3).reshape(batch, 2, height, width)


def chan_complex_to_last_dim(x: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    if channels != 2:
        raise ValueError(f"Expected two real/imag channels, got {channels}")
    return (
        x.reshape(batch, 2, 1, height, width)
        .permute(0, 2, 3, 4, 1)
        .contiguous()
    )


def sens_reduce(kspace: torch.Tensor, sens_maps: torch.Tensor) -> torch.Tensor:
    coil_images = fastmri.ifft2c(kspace)
    image = fastmri.complex_mul(
        coil_images, fastmri.complex_conj(sens_maps)
    ).sum(dim=1, keepdim=True)
    return complex_to_chan_dim(image)


def sens_expand(image: torch.Tensor, sens_maps: torch.Tensor) -> torch.Tensor:
    complex_image = chan_complex_to_last_dim(image)
    return fastmri.fft2c(fastmri.complex_mul(complex_image, sens_maps))


def center_crop_or_pad(image: torch.Tensor, size: int) -> torch.Tensor:
    """Center crop or zero-pad the last two dimensions to ``size`` square."""
    height, width = image.shape[-2:]
    pad_height = max(0, size - height)
    pad_width = max(0, size - width)
    if pad_height or pad_width:
        image = F.pad(
            image,
            (
                pad_width // 2,
                pad_width - pad_width // 2,
                pad_height // 2,
                pad_height - pad_height // 2,
            ),
        )
        height, width = image.shape[-2:]

    top = (height - size) // 2
    left = (width - size) // 2
    return image[..., top : top + size, left : left + size]


def center_uncrop(cropped: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    """Insert a center crop into a clone of the original feature tensor."""
    if cropped.shape[-2:] == original.shape[-2:]:
        return cropped

    output = original.clone()
    top = (original.shape[-2] - cropped.shape[-2]) // 2
    left = (original.shape[-1] - cropped.shape[-1]) // 2
    output[
        ...,
        top : top + cropped.shape[-2],
        left : left + cropped.shape[-1],
    ] = cropped
    return output


class FeatureStats(nn.Module):
    """Per-sample, per-real/imag-channel image statistics."""

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        means = image.mean(dim=(-2, -1))
        variances = image.var(dim=(-2, -1), unbiased=False).clamp_min(1e-11)
        return means, variances


class FeatureEncoder(nn.Module):
    def __init__(self, feature_chans: int = 32):
        super().__init__()
        self.feature_chans = feature_chans
        self.encoder = nn.Conv2d(
            2, feature_chans, kernel_size=5, padding=2, bias=True
        )

    def forward(
        self,
        image: torch.Tensor,
        means: torch.Tensor,
        variances: torch.Tensor,
    ) -> torch.Tensor:
        means = means[..., None, None]
        variances = variances[..., None, None]
        normalized = (image - means) * torch.rsqrt(variances)
        return self.encoder(normalized)


class FeatureDecoder(nn.Module):
    def __init__(self, feature_chans: int = 32):
        super().__init__()
        self.decoder = nn.Conv2d(
            feature_chans, 2, kernel_size=5, padding=2, bias=True
        )

    def forward(
        self,
        features: torch.Tensor,
        means: torch.Tensor,
        variances: torch.Tensor,
    ) -> torch.Tensor:
        means = means[..., None, None]
        variances = variances[..., None, None]
        return self.decoder(features) * torch.sqrt(variances) + means


class FeatureVarNetBlock(nn.Module):
    """One feature-space regularization and data-consistency update."""

    def __init__(
        self,
        encoder: FeatureEncoder,
        decoder: FeatureDecoder,
        feature_processor: nn.Module,
        crop_size: Optional[int],
        use_extra_feature_conv: bool = False,
    ):
        super().__init__()
        # These are the same module instances in every cascade (shared weights).
        self.encoder = encoder
        self.decoder = decoder
        self.feature_processor = feature_processor
        self.crop_size = crop_size
        self.use_extra_feature_conv = use_extra_feature_conv
        self.dc_weight = nn.Parameter(torch.ones(1))
        feature_chans = encoder.feature_chans
        self.input_norm = nn.InstanceNorm2d(feature_chans)

        if use_extra_feature_conv:
            self.output_norm = nn.InstanceNorm2d(feature_chans)
            self.output_conv = nn.Sequential(
                nn.Conv2d(
                    feature_chans,
                    feature_chans,
                    kernel_size=5,
                    padding=2,
                    bias=False,
                ),
                nn.InstanceNorm2d(feature_chans),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(
                    feature_chans,
                    feature_chans,
                    kernel_size=5,
                    padding=2,
                    bias=False,
                ),
                nn.InstanceNorm2d(feature_chans),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
            )

        self.register_buffer("zero", torch.zeros(1, 1, 1, 1, 1))

    def encode_from_kspace(
        self,
        kspace: torch.Tensor,
        sens_maps: torch.Tensor,
        means: torch.Tensor,
        variances: torch.Tensor,
    ) -> torch.Tensor:
        image = sens_reduce(kspace, sens_maps)
        return self.encoder(image, means, variances)

    def decode_to_kspace(
        self,
        features: torch.Tensor,
        sens_maps: torch.Tensor,
        means: torch.Tensor,
        variances: torch.Tensor,
    ) -> torch.Tensor:
        image = self.decoder(features, means, variances)
        return sens_expand(image, sens_maps)

    def compute_dc_term(
        self,
        features: torch.Tensor,
        sens_maps: torch.Tensor,
        means: torch.Tensor,
        variances: torch.Tensor,
        mask: torch.Tensor,
        ref_kspace: torch.Tensor,
    ) -> torch.Tensor:
        est_kspace = self.decode_to_kspace(
            features, sens_maps, means, variances
        )
        residual = torch.where(
            mask.bool(), est_kspace - ref_kspace, self.zero
        )
        return self.dc_weight * self.encode_from_kspace(
            residual, sens_maps, means, variances
        )

    def apply_regularizer(self, features: torch.Tensor) -> torch.Tensor:
        if self.crop_size is None:
            return self.feature_processor(features)

        side = min(self.crop_size, features.shape[-2], features.shape[-1])
        cropped = center_crop_or_pad(features, side)
        processed = self.feature_processor(cropped)
        return center_uncrop(processed, features)

    def forward(
        self,
        features: torch.Tensor,
        sens_maps: torch.Tensor,
        means: torch.Tensor,
        variances: torch.Tensor,
        mask: torch.Tensor,
        ref_kspace: torch.Tensor,
    ) -> torch.Tensor:
        features = self.input_norm(features)
        new_features = (
            features
            - self.compute_dc_term(
                features,
                sens_maps,
                means,
                variances,
                mask,
                ref_kspace,
            )
            - self.apply_regularizer(features)
        )

        if self.use_extra_feature_conv:
            new_features = self.output_norm(new_features)
            new_features = new_features + self.output_conv(new_features)

        return new_features


class FeatureVarNet(nn.Module):
    """Shared-weight Feature VarNet without block-wise attention."""

    def __init__(
        self,
        num_cascades: int = 12,
        feature_chans: int = 32,
        unet_chans: int = 32,
        sens_chans: int = 8,
        pools: int = 4,
        sens_pools: int = 4,
        crop_size: int = 384,
        kspace_mult_factor: float = 1e6,
        use_extra_feature_conv: bool = True,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        if num_cascades < 1:
            raise ValueError("num_cascades must be positive")
        if kspace_mult_factor <= 0:
            raise ValueError("kspace_mult_factor must be positive")

        self.num_cascades = num_cascades
        self.kspace_mult_factor = kspace_mult_factor
        self.output_size = crop_size
        self.use_checkpoint = use_checkpoint

        self.sens_net = SensitivityModel(sens_chans, sens_pools)
        self.encoder = FeatureEncoder(feature_chans)
        self.decoder = FeatureDecoder(feature_chans)
        self.stats = FeatureStats()
        self.decode_norm = nn.InstanceNorm2d(feature_chans)

        self.cascades = nn.ModuleList(
            [
                FeatureVarNetBlock(
                    encoder=self.encoder,
                    decoder=self.decoder,
                    feature_processor=FeatureUnet(
                        feature_chans=feature_chans,
                        chans=unet_chans,
                        num_pool_layers=pools,
                    ),
                    crop_size=crop_size,
                    use_extra_feature_conv=(
                        use_extra_feature_conv and index % 3 == 0
                    ),
                )
                for index in range(num_cascades)
            ]
        )

    def _run_cascade(
        self,
        cascade: FeatureVarNetBlock,
        features: torch.Tensor,
        sens_maps: torch.Tensor,
        means: torch.Tensor,
        variances: torch.Tensor,
        mask: torch.Tensor,
        ref_kspace: torch.Tensor,
    ) -> torch.Tensor:
        args = (features, sens_maps, means, variances, mask, ref_kspace)
        if self.use_checkpoint and self.training:
            return run_checkpointed(cascade, *args)
        return cascade(*args)

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        ref_kspace = masked_kspace * self.kspace_mult_factor
        sens_maps = self.sens_net(ref_kspace, mask)
        image = sens_reduce(ref_kspace, sens_maps)
        means, variances = self.stats(image)
        features = self.encoder(image, means, variances)

        for cascade in self.cascades:
            features = self._run_cascade(
                cascade,
                features,
                sens_maps,
                means,
                variances,
                mask,
                ref_kspace,
            )

        decoded = self.decoder(
            self.decode_norm(features), means, variances
        )
        kspace_pred = sens_expand(decoded, sens_maps) / self.kspace_mult_factor
        reconstruction = fastmri.rss(
            fastmri.complex_abs(fastmri.ifft2c(kspace_pred)), dim=1
        )
        return center_crop_or_pad(reconstruction, self.output_size)


def build_feature_varnet_model(args) -> FeatureVarNet:
    return FeatureVarNet(
        num_cascades=getattr(args, "fv_cascades", 12),
        feature_chans=getattr(args, "fv_feature_chans", 32),
        unet_chans=getattr(args, "fv_unet_chans", 32),
        sens_chans=getattr(args, "fv_sens_chans", 8),
        pools=getattr(args, "fv_pools", 4),
        sens_pools=getattr(args, "fv_sens_pools", 4),
        crop_size=getattr(args, "fv_crop_size", 384),
        kspace_mult_factor=getattr(args, "fv_kspace_scale", 1e6),
        use_extra_feature_conv=not getattr(args, "fv_no_extra_conv", False),
        use_checkpoint=getattr(args, "use_checkpoint", False),
    )
