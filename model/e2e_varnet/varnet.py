"""
Copyright (c) Facebook, Inc. and its affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

import math
import inspect
from typing import List, Tuple

import fastmri
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastmri.data import transforms
from torch.utils.checkpoint import checkpoint

from .unet import Unet
from common.utils import center_crop


_CHECKPOINT_SUPPORTS_USE_REENTRANT = "use_reentrant" in inspect.signature(checkpoint).parameters


def run_checkpointed(module: nn.Module, *args: torch.Tensor) -> torch.Tensor:
    if _CHECKPOINT_SUPPORTS_USE_REENTRANT:
        return checkpoint(module, *args, use_reentrant=False)
    return checkpoint(module, *args)


class NormUnet(nn.Module):
    """
    Normalized U-Net model.

    This is the same as a regular U-Net, but with normalization applied to the
    input before the U-Net. This keeps the values more numerically stable
    during training.
    """

    def __init__(
        self,
        chans: int,
        num_pools: int,
        in_chans: int = 2,
        out_chans: int = 2,
        drop_prob: float = 0.0,
    ):
        """
        Args:
            chans: Number of output channels of the first convolution layer.
            num_pools: Number of down-sampling and up-sampling layers.
            in_chans: Number of channels in the input to the U-Net model.
            out_chans: Number of channels in the output to the U-Net model.
            drop_prob: Dropout probability.
        """
        super().__init__()

        self.unet = Unet(
            in_chans=in_chans,
            out_chans=out_chans,
            chans=chans,
            num_pool_layers=num_pools,
            drop_prob=drop_prob,
        )

    def complex_to_chan_dim(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w, two = x.shape
        if two != 2:
            raise ValueError("Last dimension must be 2 for complex.")
        return x.permute(0, 4, 1, 2, 3).reshape(b, 2 * c, h, w)

    def chan_complex_to_last_dim(self, x: torch.Tensor) -> torch.Tensor:
        b, c2, h, w = x.shape
        if c2 % 2 != 0:
            raise ValueError("Channel dimension must be divisible by 2.")
        c = c2 // 2
        return x.reshape(b, 2, c, h, w).permute(0, 2, 3, 4, 1).contiguous()

    def norm(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        if c % 2 != 0:
            raise ValueError("Channel dimension must be divisible by 2.")

        # Channels are ordered as [real channels..., imaginary channels...].
        # Normalize real and imaginary groups separately per sample.
        x = x.reshape(b, 2, c // 2, h, w)

        # mean, std: (b, 2, 1, 1, 1)
        mean = x.mean(dim=(2, 3, 4), keepdim=True)
        std = x.std(dim=(2, 3, 4), keepdim=True).clamp_min(1e-11)
        x = (x - mean) / std

        x = x.reshape(b, c, h, w)

        # mean, std: (b, 2, c // 2, 1, 1)
        # -1: 기존 크기 유지
        mean = mean.expand(-1, -1, c // 2, -1, -1).reshape(b, c, 1, 1)
        std = std.expand(-1, -1, c // 2, -1, -1).reshape(b, c, 1, 1)

        return x, mean, std

    def unnorm(
        self, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
    ) -> torch.Tensor:
        return x * std + mean

    def pad(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[List[int], List[int], int, int]]:
        _, _, h, w = x.shape
        w_mult = ((w - 1) | 15) + 1
        h_mult = ((h - 1) | 15) + 1
        w_pad = [math.floor((w_mult - w) / 2), math.ceil((w_mult - w) / 2)]
        h_pad = [math.floor((h_mult - h) / 2), math.ceil((h_mult - h) / 2)]
        # TODO: fix this type when PyTorch fixes theirs
        # the documentation lies - this actually takes a list
        # https://github.com/pytorch/pytorch/blob/master/torch/nn/functional.py#L3457
        # https://github.com/pytorch/pytorch/pull/16949
        # [left, right, top, bottom]
        x = F.pad(x, w_pad + h_pad)

        return x, (h_pad, w_pad, h_mult, w_mult)

    def unpad(
        self,
        x: torch.Tensor,
        h_pad: List[int],
        w_pad: List[int],
        h_mult: int,
        w_mult: int,
    ) -> torch.Tensor:
        return x[..., h_pad[0] : h_mult - h_pad[1], w_pad[0] : w_mult - w_pad[1]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.shape[-1] == 2:
            raise ValueError("Last dimension must be 2 for complex.")

        # get shapes for unet and normalize
        x = self.complex_to_chan_dim(x)
        x, mean, std = self.norm(x)
        x, pad_sizes = self.pad(x)

        x = self.unet(x)

        # get shapes back and unnormalize
        x = self.unpad(x, *pad_sizes)
        x = self.unnorm(x, mean, std)
        x = self.chan_complex_to_last_dim(x)

        return x


class SensitivityModel(nn.Module):
    """
    Model for learning sensitivity estimation from k-space data.

    This model applies an IFFT to multichannel k-space data and then a U-Net
    to the coil images to estimate coil sensitivities. It can be used with the
    end-to-end variational network.
    """

    def __init__(
        self,
        chans: int,
        num_pools: int,
        in_chans: int = 2,
        out_chans: int = 2,
        drop_prob: float = 0.0,
    ):
        """
        Args:
            chans: Number of output channels of the first convolution layer.
            num_pools: Number of down-sampling and up-sampling layers.
            in_chans: Number of channels in the input to the U-Net model.
            out_chans: Number of channels in the output to the U-Net model.
            drop_prob: Dropout probability.
        """
        super().__init__()

        self.norm_unet = NormUnet(
            chans,
            num_pools,
            in_chans=in_chans,
            out_chans=out_chans,
            drop_prob=drop_prob,
        )

    def chans_to_batch_dim(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        b, c, h, w, comp = x.shape

        return x.view(b * c, 1, h, w, comp), b

    def batch_chans_to_chan_dim(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        bc, _, h, w, comp = x.shape
        c = bc // batch_size

        return x.view(batch_size, c, h, w, comp)

    # x: (B, C, H, W, 2)
    # fastmri.rss_complex(x, dim=1).unsqueeze(-1).unsqueeze(1): (B, 1, H, W, 1)
    def divide_root_sum_of_squares(self, x: torch.Tensor) -> torch.Tensor:
        return x / fastmri.rss_complex(x, dim=1).unsqueeze(-1).unsqueeze(1)

    # masked_kspace: (B, C, H, W, 2), C: coil 수
    # mask: (B, 1, 1, W, 1)
    def forward(self, masked_kspace: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # get low frequency line locations and mask them out
        # squeezed_mask: (B, W)
        squeezed_mask = mask[:, 0, 0, :, 0]
        cent = squeezed_mask.shape[1] // 2
        # running argmin returns the first non-zero
        # left, right: (B,)
        left = torch.argmin(squeezed_mask[:, :cent].flip(1), dim=1)
        right = torch.argmin(squeezed_mask[:, cent:], dim=1)
        num_low_freqs = torch.max(
            2 * torch.min(left, right), torch.ones_like(left)
        )  # force a symmetric center unless 1
        pad = (mask.shape[-2] - num_low_freqs + 1) // 2

        x = transforms.batched_mask_center(masked_kspace, pad, pad + num_low_freqs)

        # convert to image space
        x = fastmri.ifft2c(x)
        x, b = self.chans_to_batch_dim(x)

        # estimate sensitivities
        # input:  (B*C, 1, H, W, 2)
        # output: (B*C, 1, H, W, 2)
        x = self.norm_unet(x)
        # (B, C, H, W, 2)
        x = self.batch_chans_to_chan_dim(x, b)
        # (B, C, H, W, 2)
        x = self.divide_root_sum_of_squares(x)

        return x


def combine_and_crop(kspace_pred: torch.Tensor) -> torch.Tensor:
    result = fastmri.rss(fastmri.complex_abs(fastmri.ifft2c(kspace_pred)), dim=1)
    return center_crop(result, 384, 384)


class VarNet(nn.Module):
    """
    A full variational network model.

    This model applies a combination of soft data consistency with a U-Net
    regularizer. To use non-U-Net regularizers, use VarNetBlock.
    """

    def __init__(
        self,
        num_cascades: int = 12,
        sens_chans: int = 8,
        sens_pools: int = 4,
        chans: int = 18,
        pools: int = 4,
        use_checkpoint: bool = False,
    ):
        """
        Args:
            num_cascades: Number of cascades (i.e., layers) for variational
                network.
            sens_chans: Number of channels for sensitivity map U-Net.
            sens_pools Number of downsampling and upsampling layers for
                sensitivity map U-Net.
            chans: Number of channels for cascade U-Net.
            pools: Number of downsampling and upsampling layers for cascade
                U-Net.
        """
        super().__init__()

        self.sens_net = SensitivityModel(sens_chans, sens_pools)
        self.cascades = nn.ModuleList(
            [VarNetBlock(NormUnet(chans, pools)) for _ in range(num_cascades)]
        )
        self.use_checkpoint = use_checkpoint

    def _run_cascade(
        self,
        cascade: nn.Module,
        kspace_pred: torch.Tensor,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        sens_maps: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            return run_checkpointed(cascade, kspace_pred, masked_kspace, mask, sens_maps)
        return cascade(kspace_pred, masked_kspace, mask, sens_maps)

    def forward(self, masked_kspace: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        sens_maps = self.sens_net(masked_kspace, mask)
        kspace_pred = masked_kspace.clone()

        for cascade in self.cascades:
            kspace_pred = self._run_cascade(
                cascade,
                kspace_pred,
                masked_kspace,
                mask,
                sens_maps,
            )
        return combine_and_crop(kspace_pred)


class MoEVarNet(nn.Module):
    """Mask-routed E2E-VarNet with separate acc4 and acc8 cascade experts."""

    def __init__(
        self,
        num_cascades: int = 12,
        sens_chans: int = 8,
        sens_pools: int = 4,
        chans: int = 18,
        pools: int = 4,
        acc4_threshold: float = 6.0,
        use_checkpoint: bool = False,
        acc4_num_cascades: int = None,
        acc4_chans: int = None,
        acc8_num_cascades: int = None,
        acc8_chans: int = None,
    ):
        super().__init__()
        # Per-expert capacity: fall back to the shared num_cascades/chans when a
        # per-expert override is not given. acc8 (heavier undersampling) can be made
        # deeper/wider than acc4 by passing acc8_num_cascades / acc8_chans.
        a4_casc = acc4_num_cascades or num_cascades
        a4_ch = acc4_chans or chans
        a8_casc = acc8_num_cascades or num_cascades
        a8_ch = acc8_chans or chans

        self.sens_net = SensitivityModel(sens_chans, sens_pools)
        self.acc4_cascades = nn.ModuleList(
            [VarNetBlock(NormUnet(a4_ch, pools)) for _ in range(a4_casc)]
        )
        self.acc8_cascades = nn.ModuleList(
            [VarNetBlock(NormUnet(a8_ch, pools)) for _ in range(a8_casc)]
        )
        self.acc4_threshold = acc4_threshold
        self.use_checkpoint = use_checkpoint

    def estimate_acceleration(self, mask: torch.Tensor) -> torch.Tensor:
        squeezed_mask = mask[:, 0, 0, :, 0].float()
        sampled_cols = squeezed_mask.sum(dim=1).clamp_min(1.0)
        acceleration = squeezed_mask.shape[1] / sampled_cols
        return torch.where(
            acceleration <= self.acc4_threshold,
            torch.full_like(acceleration, 4),
            torch.full_like(acceleration, 8),
        ).long()

    def _run_expert(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        sens_maps: torch.Tensor,
        cascades: nn.ModuleList,
    ) -> torch.Tensor:
        kspace_pred = masked_kspace.clone()
        for cascade in cascades:
            if self.use_checkpoint and self.training:
                kspace_pred = run_checkpointed(
                    cascade,
                    kspace_pred,
                    masked_kspace,
                    mask,
                    sens_maps,
                )
            else:
                kspace_pred = cascade(kspace_pred, masked_kspace, mask, sens_maps)
        return combine_and_crop(kspace_pred)

    def forward(self, masked_kspace: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        acceleration = self.estimate_acceleration(mask)
        sens_maps = self.sens_net(masked_kspace, mask)
        outputs = [None] * masked_kspace.shape[0]

        for acc_value, cascades in ((4, self.acc4_cascades), (8, self.acc8_cascades)):
            indices = torch.nonzero(acceleration == acc_value, as_tuple=False).flatten()
            if indices.numel() == 0:
                continue
            expert_output = self._run_expert(
                masked_kspace.index_select(0, indices),
                mask.index_select(0, indices),
                sens_maps.index_select(0, indices),
                cascades,
            )
            for local_idx, batch_idx in enumerate(indices.tolist()):
                outputs[batch_idx] = expert_output[local_idx : local_idx + 1]

        return torch.cat(outputs, dim=0)


def build_varnet_model(
    model_type: str,
    num_cascades: int,
    chans: int,
    sens_chans: int,
    moe_acc_threshold: float = 6.0,
    use_checkpoint: bool = False,
    acc4_num_cascades: int = None,
    acc4_chans: int = None,
    acc8_num_cascades: int = None,
    acc8_chans: int = None,
) -> nn.Module:
    if model_type == "varnet":
        return VarNet(
            num_cascades=num_cascades,
            chans=chans,
            sens_chans=sens_chans,
            use_checkpoint=use_checkpoint,
        )
    if model_type == "moe_varnet":
        return MoEVarNet(
            num_cascades=num_cascades,
            chans=chans,
            sens_chans=sens_chans,
            acc4_threshold=moe_acc_threshold,
            use_checkpoint=use_checkpoint,
            acc4_num_cascades=acc4_num_cascades,
            acc4_chans=acc4_chans,
            acc8_num_cascades=acc8_num_cascades,
            acc8_chans=acc8_chans,
        )
    raise ValueError(f"Unknown model_type: {model_type}")


class VarNetBlock(nn.Module):
    """
    Model block for end-to-end variational network.

    This model applies a combination of soft data consistency with the input
    model as a regularizer. A series of these blocks can be stacked to form
    the full variational network.
    """

    def __init__(self, model: nn.Module):
        """
        Args:
            model: Module for "regularization" component of variational
                network.
        """
        super().__init__()

        self.model = model
        self.dc_weight = nn.Parameter(torch.ones(1))

    def sens_expand(self, x: torch.Tensor, sens_maps: torch.Tensor) -> torch.Tensor:
        return fastmri.fft2c(fastmri.complex_mul(x, sens_maps))

    def sens_reduce(self, x: torch.Tensor, sens_maps: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W, 2)
        x = fastmri.ifft2c(x)
        # (B, 1, H, W, 2)
        return fastmri.complex_mul(x, fastmri.complex_conj(sens_maps)).sum(
            dim=1, keepdim=True
        )

    def forward(
        self,
        current_kspace: torch.Tensor,
        ref_kspace: torch.Tensor,
        mask: torch.Tensor,
        sens_maps: torch.Tensor,
    ) -> torch.Tensor:
        zero = torch.zeros(1, 1, 1, 1, 1).to(current_kspace)
        soft_dc = torch.where(mask.bool(), current_kspace - ref_kspace, zero) * self.dc_weight
        model_term = self.sens_expand(
            self.model(self.sens_reduce(current_kspace, sens_maps)), sens_maps
        )

        return current_kspace - soft_dc - model_term
