"""Feature-domain U-Net used by Feature VarNet.

This follows the recursive U-Net in the authors' fastMRI implementation.  It
keeps ``feature_chans`` channels at both the input and output so feature maps
do not pass through the two-channel image-space bottleneck of E2E-VarNet.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.e2e_varnet.unet import ConvBlock, TransposeConvBlock


class FeatureUnetLevel(nn.Module):
    def __init__(
        self,
        child: Optional[nn.Module],
        in_chans: int,
        out_chans: int,
        drop_prob: float = 0.0,
    ):
        super().__init__()
        self.out_chans = out_chans
        self.left_block = ConvBlock(in_chans, out_chans, drop_prob)
        self.child = child

        if child is not None:
            if not isinstance(child, FeatureUnetLevel):
                raise TypeError("child must be a FeatureUnetLevel")
            self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)
            self.upsample = TransposeConvBlock(child.out_chans, out_chans)
            self.right_block = ConvBlock(2 * out_chans, out_chans, drop_prob)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        image = self.left_block(image)
        if self.child is None:
            return image

        child_output = self.child(self.downsample(image))
        upsampled = self.upsample(child_output)
        return self.right_block(torch.cat((image, upsampled), dim=1))


class FeatureUnet(nn.Module):
    """U-Net regularizer mapping a feature tensor back to the same feature space."""

    def __init__(
        self,
        feature_chans: int = 32,
        chans: int = 32,
        num_pool_layers: int = 4,
        drop_prob: float = 0.0,
    ):
        super().__init__()
        if feature_chans < 1 or chans < 1:
            raise ValueError("feature_chans and chans must be positive")
        if num_pool_layers < 1:
            raise ValueError("num_pool_layers must be positive")

        self.factor = 2**num_pool_layers

        planes = 2**num_pool_layers
        layer = None
        for _ in range(num_pool_layers):
            planes //= 2
            layer = FeatureUnetLevel(
                layer,
                in_chans=planes * chans,
                out_chans=2 * planes * chans,
                drop_prob=drop_prob,
            )

        self.layer = FeatureUnetLevel(
            layer,
            in_chans=feature_chans,
            out_chans=chans,
            drop_prob=drop_prob,
        )
        self.final_conv = nn.Sequential(
            nn.Conv2d(chans, feature_chans, kernel_size=1, bias=False),
            nn.InstanceNorm2d(feature_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        height, width = image.shape[-2:]
        pad_height = (-height) % self.factor
        pad_width = (-width) % self.factor
        if pad_height or pad_width:
            image = F.pad(image, (0, pad_width, 0, pad_height), mode="reflect")

        output = self.final_conv(self.layer(image))
        return output[..., :height, :width]
