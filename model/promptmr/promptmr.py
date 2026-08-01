"""PromptMR+ (promptmr_v2) ported into the dongdong codebase.

Source: hellopipu/PromptMR-plus ``models/promptmr_v2.py`` (Rutgers
non-commercial research license; fastMRI-derived ops are MIT). Ported verbatim
except:
  * imports point at ``.mri_ops`` / ``.blocks`` (dongdong's fastmri package),
  * the upstream ``main`` bug in ``PromptMRBlock.forward`` where ``self.n_buffer``
    is undefined is fixed to ``self.model.n_buffer`` (matches commit 82423b15),
  * a ``PromptMRWrapper`` + ``build_promptmr_model`` adapt PromptMR's dict output
    and extra forward args to the dongdong training/harness contract
    ``model(masked_kspace, mask, num_low_frequencies=None) -> (B, 384, 384)``.
"""

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.utils.checkpoint  # noqa: F401  (ensures torch.utils.checkpoint.checkpoint is importable)
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from common.utils import center_crop

from .mri_ops import ifft2c, complex_mul, rss, complex_abs, rss_complex, sens_expand, sens_reduce
from .blocks import KspaceACSExtractor, conv, CAB, DownBlock, UpBlock, SkipBlock, PromptBlock


class PromptUnet(nn.Module):
    def __init__(self,
                 in_chans: int,
                 out_chans: int,
                 n_feat0: int,
                 feature_dim: List[int],
                 prompt_dim: List[int],
                 len_prompt: List[int],
                 prompt_size: List[int],
                 n_enc_cab: List[int],
                 n_dec_cab: List[int],
                 n_skip_cab: List[int],
                 n_bottleneck_cab: int,
                 kernel_size=3,
                 reduction=4,
                 act=nn.PReLU(),
                 bias=False,
                 no_use_ca=False,
                 learnable_prompt=False,
                 adaptive_input=False,
                 n_buffer=0,
                 n_history=0,
                 ):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_history = n_history
        self.n_buffer = n_buffer if adaptive_input else 0

        in_chans = in_chans * (1 + self.n_buffer) if adaptive_input else in_chans
        out_chans = out_chans * (1 + self.n_buffer) if adaptive_input else in_chans

        # Feature extraction
        self.feat_extract = conv(in_chans, n_feat0, kernel_size, bias=bias)

        # Encoder - 3 DownBlocks
        self.enc_level1 = DownBlock(n_feat0, feature_dim[0], n_enc_cab[0], kernel_size, reduction, bias, act, no_use_ca, first_act=True)
        self.enc_level2 = DownBlock(feature_dim[0], feature_dim[1], n_enc_cab[1], kernel_size, reduction, bias, act, no_use_ca)
        self.enc_level3 = DownBlock(feature_dim[1], feature_dim[2], n_enc_cab[2], kernel_size, reduction, bias, act, no_use_ca)

        # Skip Connections - 3 SkipBlocks
        self.skip_attn1 = SkipBlock(n_feat0, n_skip_cab[0], kernel_size, reduction, bias, act, no_use_ca)
        self.skip_attn2 = SkipBlock(feature_dim[0], n_skip_cab[1], kernel_size, reduction, bias, act, no_use_ca)
        self.skip_attn3 = SkipBlock(feature_dim[1], n_skip_cab[2], kernel_size, reduction, bias, act, no_use_ca)

        # Bottleneck
        self.bottleneck = nn.Sequential(*[CAB(feature_dim[2], kernel_size, reduction, bias, act, no_use_ca)
                                          for _ in range(n_bottleneck_cab)])
        # Decoder - 3 UpBlocks
        self.prompt_level3 = PromptBlock(prompt_dim[2], len_prompt[2], prompt_size[2], feature_dim[2], learnable_prompt)
        self.dec_level3 = UpBlock(feature_dim[2], feature_dim[1], prompt_dim[2], n_dec_cab[2], kernel_size, reduction, bias, act, no_use_ca, n_history)

        self.prompt_level2 = PromptBlock(prompt_dim[1], len_prompt[1], prompt_size[1], feature_dim[1], learnable_prompt)
        self.dec_level2 = UpBlock(feature_dim[1], feature_dim[0], prompt_dim[1], n_dec_cab[1], kernel_size, reduction, bias, act, no_use_ca, n_history)

        self.prompt_level1 = PromptBlock(prompt_dim[0], len_prompt[0], prompt_size[0], feature_dim[0], learnable_prompt)
        self.dec_level1 = UpBlock(feature_dim[0], n_feat0, prompt_dim[0], n_dec_cab[0], kernel_size, reduction, bias, act, no_use_ca, n_history)

        # OutConv
        self.conv_last = conv(n_feat0, out_chans, 5, bias=bias)

    def forward(self, x, history_feat: Optional[List[torch.Tensor]] = None):
        if history_feat is None:
            history_feat = [None, None, None]

        history_feat3, history_feat2, history_feat1 = history_feat
        # History is disabled in the competition configuration.  Avoid cloning
        # three large feature maps per cascade (and again during checkpoint
        # recomputation) when those tensors can never be consumed.
        current_feat = [] if self.n_history > 0 else None

        # 0. featue extraction
        x = self.feat_extract(x)

        # 1. encoder
        x, enc1 = self.enc_level1(x)
        x, enc2 = self.enc_level2(x)
        x, enc3 = self.enc_level3(x)

        # 2. bottleneck
        x = self.bottleneck(x)

        # 3. decoder
        if current_feat is not None:
            current_feat.append(x.clone())
        dec_prompt3 = self.prompt_level3(x)
        x = self.dec_level3(x, dec_prompt3, self.skip_attn3(enc3), history_feat3)

        if current_feat is not None:
            current_feat.append(x.clone())
        dec_prompt2 = self.prompt_level2(x)
        x = self.dec_level2(x, dec_prompt2, self.skip_attn2(enc2), history_feat2)

        if current_feat is not None:
            current_feat.append(x.clone())
        dec_prompt1 = self.prompt_level1(x)
        x = self.dec_level1(x, dec_prompt1, self.skip_attn1(enc1), history_feat1)

        # 4. last conv
        if self.n_history > 0:
            # Build a NEW list instead of mutating the input in place. Under
            # gradient checkpointing the same list is threaded through every
            # cascade; in-place writes would let a later cascade corrupt the
            # saved input that an earlier cascade re-reads during recompute,
            # producing wrong gradients. (Diverges from upstream, on purpose.)
            new_history = []
            for i, history_feat_i in enumerate(history_feat):
                if history_feat_i is None:  # first cascade: repeat the current feature
                    new_history.append(torch.tile(current_feat[i], (1, self.n_history, 1, 1)))
                else:  # rest: pop the oldest feature and append the current one
                    new_history.append(torch.cat([current_feat[i], history_feat_i[:, :-self.feature_dim[2 - i]]], dim=1))
            history_feat = new_history
        return self.conv_last(x), history_feat


class NormPromptUnet(nn.Module):
    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        n_feat0: int,
        feature_dim: List[int],
        prompt_dim: List[int],
        len_prompt: List[int],
        prompt_size: List[int],
        n_enc_cab: List[int],
        n_dec_cab: List[int],
        n_skip_cab: List[int],
        n_bottleneck_cab: int,
        no_use_ca: bool = False,
        learnable_prompt=False,
        adaptive_input=False,
        n_buffer=0,
        n_history=0,
    ):

        super().__init__()
        self.n_history = n_history
        self.n_buffer = n_buffer if adaptive_input else 0
        self.unet = PromptUnet(in_chans=in_chans,
                               out_chans=out_chans,
                               n_feat0=n_feat0,
                               feature_dim=feature_dim,
                               prompt_dim=prompt_dim,
                               len_prompt=len_prompt,
                               prompt_size=prompt_size,
                               n_enc_cab=n_enc_cab,
                               n_dec_cab=n_dec_cab,
                               n_skip_cab=n_skip_cab,
                               n_bottleneck_cab=n_bottleneck_cab,
                               no_use_ca=no_use_ca,
                               learnable_prompt=learnable_prompt,
                               adaptive_input=adaptive_input,
                               n_buffer=n_buffer,
                               n_history=n_history,
                               )

    def complex_to_chan_dim(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w, two = x.shape
        assert two == 2
        return rearrange(x, 'b c h w two -> b (two c) h w')

    def chan_complex_to_last_dim(self, x: torch.Tensor) -> torch.Tensor:
        b, c2, h, w = x.shape
        assert c2 % 2 == 0
        return rearrange(x, 'b (two c) h w -> b c h w two', two=2).contiguous()

    def norm(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        x = x.reshape(b, c * h * w)

        mean = x.mean(dim=1).view(b, 1, 1, 1)
        std = x.std(dim=1).view(b, 1, 1, 1)

        x = x.view(b, c, h, w)
        # +eps guards against std==0 (constant / all-zero slice, e.g. a clamped
        # volume-edge adjacent slice), which would otherwise emit NaNs that
        # propagate through the whole UNet and unnorm. eps is negligible vs real
        # feature std, so trained-model behavior is unchanged.
        return (x - mean) / (std + 1e-12), mean, std

    def unnorm(self, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return x * std + mean

    def pad(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[List[int], List[int], int, int]]:
        _, _, h, w = x.shape
        w_mult = ((w - 1) | 7) + 1
        h_mult = ((h - 1) | 7) + 1
        w_pad = [math.floor((w_mult - w) / 2), math.ceil((w_mult - w) / 2)]
        h_pad = [math.floor((h_mult - h) / 2), math.ceil((h_mult - h) / 2)]
        x = F.pad(x, w_pad + h_pad)

        return x, (h_pad, w_pad, h_mult, w_mult)

    def unpad(self, x: torch.Tensor,
              h_pad: List[int], w_pad: List[int], h_mult: int, w_mult: int) -> torch.Tensor:
        return x[..., h_pad[0]: h_mult - h_pad[1], w_pad[0]: w_mult - w_pad[1]]

    def forward(self, x: torch.Tensor,
                history_feat: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
                buffer: torch.Tensor = None):
        if not x.shape[-1] == 2:
            raise ValueError("Last dimension must be 2 for complex.")
        cc = x.shape[1]
        if buffer is not None:
            x = torch.cat([x, buffer], dim=1)

        # get shapes for unet and normalize
        x = self.complex_to_chan_dim(x)
        x, mean, std = self.norm(x)
        x, pad_sizes = self.pad(x)

        x, history_feat = self.unet(x, history_feat)

        # get shapes back and unnormalize
        x = self.unpad(x, *pad_sizes)
        x = self.unnorm(x, mean, std)
        x = self.chan_complex_to_last_dim(x)

        if buffer is not None:
            x, _, latent, _ = torch.split(x, [cc, cc, cc, x.shape[1] - 3 * cc], dim=1)
        else:
            latent = None
        return x, latent, history_feat


class PromptMRBlock(nn.Module):

    def __init__(self, model: nn.Module, num_adj_slices=5):

        super().__init__()
        self.num_adj_slices = num_adj_slices
        self.model = model
        self.dc_weight = nn.Parameter(torch.ones(1))

    def forward(
        self,
        current_img: torch.Tensor,
        img_zf: torch.Tensor,
        latent: torch.Tensor,
        mask: torch.Tensor,
        sens_maps: torch.Tensor,
        history_feat: Optional[Tuple[torch.Tensor, ...]] = None
    ):
        zero = torch.zeros(1, 1, 1, 1, 1).to(current_img)
        current_kspace = sens_expand(current_img, sens_maps, self.num_adj_slices)
        # [B, num_adj_slices, H, W, 2]  
        ffx = sens_reduce(torch.where(mask, current_kspace, zero), sens_maps, self.num_adj_slices)
        # x_i: 현재 이미지 추청, A*x_i: MFS(x_i), A^H*A*x+i
        if self.model.n_buffer > 0:
            # adaptive input. buffer: A^H*A*x_i, s_i, x0, A^H*A*x_i-x0
            buffer = torch.cat([ffx] + [latent] * (self.model.n_buffer - 3) + [img_zf, ffx - img_zf], dim=1)
        else:
            buffer = None

        soft_dc = (ffx - img_zf) * self.dc_weight
        model_term, latent, history_feat = self.model(current_img, history_feat, buffer)
        img_pred = current_img - soft_dc - model_term
        return img_pred, latent, history_feat


class PromptMR(nn.Module):

    def __init__(
        self,
        num_cascades: int,
        num_adj_slices: int,
        n_feat0: int,
        feature_dim: List[int],
        prompt_dim: List[int],
        sens_n_feat0: int,
        sens_feature_dim: List[int],
        sens_prompt_dim: List[int],
        len_prompt: List[int],
        prompt_size: List[int],
        n_enc_cab: List[int],
        n_dec_cab: List[int],
        n_skip_cab: List[int],
        n_bottleneck_cab: int,
        no_use_ca: bool = False,
        sens_len_prompt: Optional[List[int]] = None,
        sens_prompt_size: Optional[List[int]] = None,
        sens_n_enc_cab: Optional[List[int]] = None,
        sens_n_dec_cab: Optional[List[int]] = None,
        sens_n_skip_cab: Optional[List[int]] = None,
        sens_n_bottleneck_cab: Optional[List[int]] = None,
        sens_no_use_ca: Optional[bool] = None,
        mask_center: bool = True,
        learnable_prompt: bool = False,
        adaptive_input: bool = False,
        n_buffer: int = 4,
        n_history: int = 0,
        use_sens_adj: bool = True,
        sens_per_coil_ckpt: bool = False,
    ):

        super().__init__()
        self.num_cascades = num_cascades
        self.num_adj_slices = num_adj_slices
        self.center_slice = num_adj_slices // 2
        self.n_history = n_history
        self.n_buffer = n_buffer
        self.sens_net = SensitivityModel(
            num_adj_slices=num_adj_slices,
            n_feat0=sens_n_feat0,
            feature_dim=sens_feature_dim,
            prompt_dim=sens_prompt_dim,
            len_prompt=sens_len_prompt if sens_len_prompt is not None else len_prompt,
            prompt_size=sens_prompt_size if sens_prompt_size is not None else prompt_size,
            n_enc_cab=sens_n_enc_cab if sens_n_enc_cab is not None else n_enc_cab,
            n_dec_cab=sens_n_dec_cab if sens_n_dec_cab is not None else n_dec_cab,
            n_skip_cab=sens_n_skip_cab if sens_n_skip_cab is not None else n_skip_cab,
            n_bottleneck_cab=sens_n_bottleneck_cab if sens_n_bottleneck_cab is not None else n_bottleneck_cab,
            no_use_ca=sens_no_use_ca if sens_no_use_ca is not None else no_use_ca,
            mask_center=mask_center,
            learnable_prompt=learnable_prompt,
            use_sens_adj=use_sens_adj,
            sens_per_coil_ckpt=sens_per_coil_ckpt,
        )
        # DC + denoiser in each cascade
        self.cascades = nn.ModuleList([
            PromptMRBlock(
                NormPromptUnet(
                    in_chans=2 * num_adj_slices,
                    out_chans=2 * num_adj_slices,
                    n_feat0=n_feat0,
                    feature_dim=feature_dim,
                    prompt_dim=prompt_dim,
                    len_prompt=len_prompt,
                    prompt_size=prompt_size,
                    n_enc_cab=n_enc_cab,
                    n_dec_cab=n_dec_cab,
                    n_skip_cab=n_skip_cab,
                    n_bottleneck_cab=n_bottleneck_cab,
                    no_use_ca=no_use_ca,
                    learnable_prompt=learnable_prompt,
                    adaptive_input=adaptive_input,
                    n_buffer=n_buffer,
                    n_history=n_history
                ),
                num_adj_slices=num_adj_slices
            ) for _ in range(num_cascades)
        ])

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: torch.Tensor,
        mask_type: Tuple[str] = ("cartesian",),
        use_checkpoint: bool = False,
        checkpoint_sens_outer: bool = True,
        uncheckpoint_last: int = 0,
        compute_sens_per_coil: bool = False,  # can further reduce the memory usage
        return_aux: bool = True,
    ) -> torch.Tensor:
        '''
        Args:
            masked_kspace: (bs, nc, h, w, 2) input k-space data
            mask: (bs, 1, h, w) or (bs, nc, h, w) mask
            num_low_frequencies: (bs) number of low frequencies
            mask_type: (str) mask type
            use_checkpoint: (bool) whether to use checkpointing during training
            checkpoint_sens_outer: (bool) checkpoint the whole sensitivity model
            uncheckpoint_last: (int) number of final cascades whose internal
                activations are retained instead of recomputed during backward
            compute_sens_per_coil: (bool) whether to compute sensitivity maps per coil for memory saving
        '''

        if use_checkpoint and checkpoint_sens_outer:
            sens_maps = torch.utils.checkpoint.checkpoint(
                self.sens_net, masked_kspace, mask, num_low_frequencies, mask_type, compute_sens_per_coil,
                use_reentrant=False)
        else:
            sens_maps = self.sens_net(masked_kspace, mask, num_low_frequencies, mask_type, compute_sens_per_coil)

        img_zf = sens_reduce(masked_kspace, sens_maps, self.num_adj_slices)
        img_pred = img_zf.clone()
        latent = img_zf.clone()
        history_feat = None

        # If VRAM permits, keeping the last few cascades' activations avoids one
        # full PromptUnet recomputation per selected cascade.  Choose the LAST
        # cascades so their saved activations are consumed/freed first in backward;
        # uncheckpointing early cascades would keep them alive for longer.
        checkpoint_count = max(0, len(self.cascades) - int(uncheckpoint_last))
        for cascade_idx, cascade in enumerate(self.cascades):
            if use_checkpoint and cascade_idx < checkpoint_count:
                img_pred, latent, history_feat = torch.utils.checkpoint.checkpoint(
                    cascade, img_pred, img_zf, latent, mask, sens_maps, history_feat, use_reentrant=False)
            else:
                img_pred, latent, history_feat = cascade(img_pred, img_zf, latent, mask, sens_maps, history_feat)

        # get central slice of rss as final output
        img_pred = torch.chunk(img_pred, self.num_adj_slices, dim=1)[self.center_slice]
        sens_maps = torch.chunk(sens_maps, self.num_adj_slices, dim=1)[self.center_slice]
        img_pred = rss(complex_abs(complex_mul(img_pred, sens_maps)), dim=1)

        result = {'img_pred': img_pred}
        if return_aux:
            # The upstream API exposes these diagnostics.  Training/reconstruction
            # through PromptMRWrapper only consumes img_pred, so skip an otherwise
            # unused 15-coil IFFT on that hot path.
            img_zf = torch.chunk(masked_kspace, self.num_adj_slices, dim=1)[self.center_slice]
            result['img_zf'] = rss(complex_abs(ifft2c(img_zf)), dim=1)
            result['sens_maps'] = torch.view_as_complex(sens_maps)
        return result


class SensitivityModel(nn.Module):

    def __init__(
        self,
        num_adj_slices: int,
        n_feat0: int,
        feature_dim: List[int],
        prompt_dim: List[int],
        len_prompt: List[int],
        prompt_size: List[int],
        n_enc_cab: List[int],
        n_dec_cab: List[int],
        n_skip_cab: List[int],
        n_bottleneck_cab: int,
        no_use_ca: bool = False,
        mask_center: bool = True,
        learnable_prompt=False,
        use_sens_adj: bool = True,
        sens_per_coil_ckpt: bool = False,
    ):

        super().__init__()
        self.mask_center = mask_center
        self.num_adj_slices = num_adj_slices
        self.use_sens_adj = use_sens_adj
        # Read by compute_sens: gradient-checkpoint each coil/chunk so the backward
        # recompute holds one chunk of sens activations at a time, not all coils.
        self.sens_per_coil_ckpt = sens_per_coil_ckpt
        self.norm_unet = NormPromptUnet(in_chans=2 * self.num_adj_slices if use_sens_adj else 2,
                                        out_chans=2 * self.num_adj_slices if use_sens_adj else 2,
                                        n_feat0=n_feat0,
                                        feature_dim=feature_dim,
                                        prompt_dim=prompt_dim,
                                        len_prompt=len_prompt,
                                        prompt_size=prompt_size,
                                        n_enc_cab=n_enc_cab,
                                        n_dec_cab=n_dec_cab,
                                        n_skip_cab=n_skip_cab,
                                        n_bottleneck_cab=n_bottleneck_cab,
                                        no_use_ca=no_use_ca,
                                        learnable_prompt=learnable_prompt,
                                        )
        self.kspace_acs_extractor = KspaceACSExtractor(mask_center)

    def chans_to_batch_dim(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        b = x.shape[0]
        if self.use_sens_adj:
            x = rearrange(x, 'b (adj coil) h w two -> (b coil) adj h w two', adj=self.num_adj_slices)
        else:
            x = rearrange(x, 'b adj_coil h w two -> (b adj_coil) 1 h w two')
        return x, b

    def batch_chans_to_chan_dim(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        if self.use_sens_adj:
            x = rearrange(x, '(b coil) adj h w two -> b (adj coil) h w two', b=batch_size, adj=self.num_adj_slices)
        else:
            x = rearrange(x, '(b adj_coil) 1 h w two -> b adj_coil h w two', b=batch_size)

        return x

    def divide_root_sum_of_squares(self, x: torch.Tensor) -> torch.Tensor:

        b, adj_coil, h, w, two = x.shape
        coil = adj_coil // self.num_adj_slices
        x = x.view(b, self.num_adj_slices, coil, h, w, two)
        # +eps guards true-background pixels where every coil of the sens map is
        # ~0 (0/0 -> NaN). eps is negligible vs any real coil energy.
        x = x / (rss_complex(x, dim=2) + 1e-12).unsqueeze(-1).unsqueeze(2)

        return x.view(b, adj_coil, h, w, two)

    def compute_sens(self, model: nn.Module, images: torch.Tensor, compute_per_coil: bool) -> torch.Tensor:
        bc = images.shape[0]  # batch_size * n_coils
        # `step` = how many coil-images to push through the sens UNet per forward:
        #   compute_per_coil=True -> train_sens_chunk (1 by default; training path)
        #   else                  -> `sens_chunk` if set, otherwise all `bc` at once.
        # All three are numerically identical (per-sample norm/attention, no
        # cross-sample mixing); only the speed/peak-memory trade-off differs.
        # Batching is much faster at inference where no_grad frees activations, so
        # inference sets compute_per_coil=False (see test_part.load_model). If a
        # very-high-coil volume OOMs, cap peak memory via `self.sens_chunk = K`.
        if compute_per_coil:
            # Training-only speed/memory trade-off.  Chunking two or more coils
            # reduces Python/kernel-launch overhead while the inner checkpoint
            # still bounds backward activation memory to one chunk.
            step = getattr(self, "train_sens_chunk", 1)
        else:
            step = getattr(self, "sens_chunk", 0) or bc
        step = max(1, min(int(step), bc))

        # Per-chunk gradient checkpointing keeps sensitivity activations bounded
        # to one chunk during backward.  It works both by itself (the preferred
        # low-memory/non-nested path) and inside the legacy whole-sensitivity
        # checkpoint. Gated on grad being enabled, so inference is unaffected.
        ckpt = getattr(self, "sens_per_coil_ckpt", False) and torch.is_grad_enabled()
        if step >= bc and not ckpt:
            return model(images)[0]
        output = []
        for i in range(0, bc, step):
            chunk = images[i:i + step]
            if ckpt:
                out = torch.utils.checkpoint.checkpoint(
                    lambda x: model(x)[0], chunk, use_reentrant=False)
            else:
                out = model(chunk)[0]
            output.append(out)
        return torch.cat(output, dim=0)

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: Optional[Union[int, torch.Tensor]] = None,
        mask_type: Tuple[str] = ("cartesian",),
        compute_per_coil: bool = False,
    ) -> torch.Tensor:

        masked_kspace_acs = self.kspace_acs_extractor(masked_kspace, mask, num_low_frequencies, mask_type)
        # convert to image space
        images, batches = self.chans_to_batch_dim(ifft2c(masked_kspace_acs))

        return self.divide_root_sum_of_squares(
            self.batch_chans_to_chan_dim(self.compute_sens(self.norm_unet, images, compute_per_coil), batches)
        )


# ---------------------------------------------------------------------------
# dongdong integration: adapter + builder
# ---------------------------------------------------------------------------


class PromptMRWrapper(nn.Module):
    """Adapt PromptMR to the dongdong contract.

    PromptMR.forward needs ``num_low_frequencies`` / ``mask_type`` and returns a
    dict; the training loop and the fixed harness call ``model(kspace, mask)``
    (optionally with num_low_frequencies) and expect a ``(B, 384, 384)`` real
    magnitude image. This wrapper bridges the two, applies gradient checkpointing
    only in training, and center-crops/pads to the challenge target size.
    """

    def __init__(self, net: PromptMR, use_checkpoint: bool = False,
                 checkpoint_sens_outer: bool = True, uncheckpoint_last: int = 0,
                 compute_sens_per_coil: bool = True, crop_size: int = 384):
        super().__init__()
        self.net = net
        self.use_checkpoint = use_checkpoint
        self.checkpoint_sens_outer = checkpoint_sens_outer
        self.uncheckpoint_last = uncheckpoint_last
        self.compute_sens_per_coil = compute_sens_per_coil
        self.crop_size = crop_size

    def forward(self, masked_kspace: torch.Tensor, mask: torch.Tensor,
                num_low_frequencies: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = mask.bool()
        if num_low_frequencies is None:
            # -1 => KspaceACSExtractor auto-detects the ACS width from the mask
            num_low_frequencies = torch.full(
                (masked_kspace.shape[0],), -1, dtype=torch.long, device=masked_kspace.device)
        out = self.net(
            masked_kspace,
            mask,
            num_low_frequencies,
            mask_type=("cartesian",),
            use_checkpoint=self.use_checkpoint and self.training,
            checkpoint_sens_outer=self.checkpoint_sens_outer,
            uncheckpoint_last=self.uncheckpoint_last,
            compute_sens_per_coil=self.compute_sens_per_coil,
            return_aux=False,
        )
        img = out["img_pred"]  # (B, H, W) magnitude
        return center_crop(img, self.crop_size, self.crop_size)


def _feature_dims(n: int) -> List[int]:
    # official ratios: feature_dim = [1.5, 2.0, 2.5] * n_feat0 (48 -> [72,96,120])
    return [int(round(1.5 * n)), 2 * n, int(round(2.5 * n))]


def _prompt_dims(n: int) -> List[int]:
    # official ratios: prompt_dim = [0.5, 1.0, 1.5] * n_feat0 (48 -> [24,48,72])
    return [int(round(0.5 * n)), n, int(round(1.5 * n))]


def build_promptmr_model(args) -> PromptMRWrapper:
    # getattr defaults mirror model/promptmr/__init__.add_model_args so the fixed
    # harness never AttributeErrors even if a checkpoint predates an arg.
    n = getattr(args, "pmr_n_feat0", 32)
    sn = getattr(args, "pmr_sens_n_feat0", 16)
    adaptive_input = not getattr(args, "pmr_no_adaptive_input", False)
    n_buffer = getattr(args, "pmr_n_buffer", 4) if adaptive_input else 0
    # buffer = [ffx] + [latent]*(n_buffer-3) + [img_zf, ffx-img_zf] needs n_buffer>=3
    # to stay consistent with in_chans = 2*adj*(1+n_buffer).
    if adaptive_input and n_buffer < 3:
        raise ValueError(f"--pmr-n-buffer must be >= 3 when adaptive input is on (got {n_buffer})")
    no_use_ca = not getattr(args, "pmr_use_ca", False)  # default: channel attention removed

    num_cascades = int(getattr(args, "pmr_cascades", 8))
    uncheckpoint_last = int(getattr(args, "pmr_uncheckpoint_last", 0))
    if uncheckpoint_last < 0 or uncheckpoint_last > num_cascades:
        raise ValueError(
            f"--pmr-uncheckpoint-last must be between 0 and --pmr-cascades "
            f"({num_cascades}), got {uncheckpoint_last}"
        )

    net = PromptMR(
        num_cascades=num_cascades,
        num_adj_slices=getattr(args, "pmr_adj_slices", 3),
        n_feat0=n,
        feature_dim=_feature_dims(n),
        prompt_dim=_prompt_dims(n),
        sens_n_feat0=sn,
        sens_feature_dim=_feature_dims(sn),
        sens_prompt_dim=_prompt_dims(sn),
        len_prompt=[5, 5, 5],
        prompt_size=[64, 32, 16],
        n_enc_cab=[2, 3, 3],
        n_dec_cab=[2, 2, 3],
        n_skip_cab=[1, 1, 1],
        n_bottleneck_cab=3,
        no_use_ca=no_use_ca,
        mask_center=True,
        learnable_prompt=getattr(args, "pmr_learnable_prompt", False),
        adaptive_input=adaptive_input,
        n_buffer=n_buffer,
        n_history=getattr(args, "pmr_n_history", 0),
        use_sens_adj=True,
        sens_per_coil_ckpt=getattr(args, "pmr_sens_checkpoint", False),
    )
    train_sens_chunk = int(getattr(args, "pmr_sens_chunk", 1))
    if train_sens_chunk < 1:
        raise ValueError(f"--pmr-sens-chunk must be at least 1 (got {train_sens_chunk})")
    net.sens_net.train_sens_chunk = train_sens_chunk
    return PromptMRWrapper(
        net,
        use_checkpoint=getattr(args, "use_checkpoint", False),
        checkpoint_sens_outer=not getattr(args, "pmr_no_sens_outer_checkpoint", False),
        uncheckpoint_last=uncheckpoint_last,
        compute_sens_per_coil=not getattr(args, "pmr_no_sens_per_coil", False),
    )
