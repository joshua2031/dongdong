"""MRAugment for the dongdong FastMRI pipeline (physics-based image augmentation).

Ported/adapted from z-fabian/MRAugment ``mraugment/data_augment.py`` (arXiv
2106.14947). Augmentation runs on the FULLY-SAMPLED multi-coil k-space, before
undersampling, and regenerates a consistent RSS target.

Adaptations for this codebase:
  * Operates on the adjacent-slice stack ``(num_adj_slices*coil, H, W, 2)``: one
    sampled geometric transform is applied to every coil-channel, so all
    adjacent slices stay aligned. The target is regenerated from the augmented
    CENTER slice only.
  * ``rot90`` is disabled by default (``--aug-weight-rot90 0``): a 90 deg rotation
    transposes H/W, which breaks the fixed column mask (368 wide) and the fixed
    640x368 shape assumed downstream. All other transforms preserve shape.
  * When a geometric transform actually fires, the per-slice bounding-box mask
    can no longer be trusted (annotations are not warped), so the caller drops
    the bbox loss term for that sample (bbox_mask set to zeros). Warping bbox
    coordinates through the 640x368->384 crop is left as a future improvement.
  * The scheduling epoch is stored in a shared tensor so DataLoader worker
    processes (fork) observe ``set_epoch`` updates from the main process.

Reference schedule (exp): p(t<D)=0, else
    p(t) = p_max/(1-e^{-c}) * (1 - e^{-c (t-D)/(T-D)}),  c = aug_exp_decay.
Knee defaults: p_max=0.55, c=5, D=0, T=num_epochs.
"""

from math import exp
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from fastmri import fft2c, ifft2c, rss_complex


def _complex_channel_first(x):
    # (C, H, W, 2) -> (2, C, H, W)
    assert x.shape[-1] == 2 and x.dim() == 4
    return x.permute(3, 0, 1, 2)


def _complex_channel_last(x):
    # (2, C, H, W) -> (C, H, W, 2)
    assert x.shape[0] == 2 and x.dim() == 4
    return x.permute(1, 2, 3, 0)


def _center_crop_pad(x, height, width):
    """Center crop (or zero-pad) the last two dims to (height, width).

    Matches ``common.utils.center_crop`` math (height-crop, width-pad for the
    640x368 -> 384x384 case) but stays on CPU / shape-agnostic for use inside
    DataLoader workers.
    """
    h, w = x.shape[-2], x.shape[-1]
    if h < height:
        p1 = (height - h) // 2
        p2 = height - h - p1
        x = F.pad(x, (0, 0, p1, p2))
        h = height
    if w < width:
        p1 = (width - w) // 2
        p2 = width - w - p1
        x = F.pad(x, (p1, p2, 0, 0))
        w = width
    sh = (h - height) // 2
    sw = (w - width) // 2
    return x[..., sh:sh + height, sw:sw + width]


class AugmentationPipeline:
    """Samples and applies channel-consistent geometric augmentations."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.weight_dict = {
            'translation': cfg.aug_weight_translation,
            'rotation': cfg.aug_weight_rotation,
            'scaling': cfg.aug_weight_scaling,
            'shearing': cfg.aug_weight_shearing,
            'rot90': cfg.aug_weight_rot90,
            'fliph': cfg.aug_weight_fliph,
            'flipv': cfg.aug_weight_flipv,
        }
        self.augmentation_strength = 0.0
        # Seed from the run seed so single-process training (num_workers==0, the
        # default) is reproducible; seed_fix()/torch.manual_seed do NOT reach this
        # standalone RandomState. For num_workers>0, load_data._seed_worker
        # re-seeds this rng per worker (distinct streams). seed=None keeps the old
        # nondeterministic behavior as an explicit escape hatch.
        self.rng = np.random.RandomState(getattr(cfg, "seed", None))

    def set_augmentation_strength(self, p):
        self.augmentation_strength = p

    def random_apply(self, name):
        return self.rng.uniform() < self.weight_dict[name] * self.augmentation_strength

    def augment_image(self, im, max_output_size=None):
        """Augment a complex image ``(C, H, W, 2)``. Returns ``(im, applied)``."""
        applied = False
        im = _complex_channel_first(im)  # (2, C, H, W)

        # -------- pixel-preserving transforms --------
        if self.random_apply('fliph'):
            applied = True
            im = TF.hflip(im)
        if self.random_apply('flipv'):
            applied = True
            im = TF.vflip(im)
        if self.random_apply('rot90'):  # disabled by default (breaks fixed shape)
            applied = True
            k = self.rng.randint(1, 4)
            im = torch.rot90(im, k, dims=[-2, -1])
        if self.random_apply('translation'):
            applied = True
            h, w = im.shape[-2:]
            t_x = int(self.rng.uniform(-self.cfg.aug_max_translation_x, self.cfg.aug_max_translation_x) * h)
            t_y = int(self.rng.uniform(-self.cfg.aug_max_translation_y, self.cfg.aug_max_translation_y) * w)
            pad, top, left = self._get_translate_padding_and_crop(im, (t_x, t_y))
            im = TF.pad(im, padding=pad, padding_mode='reflect')
            im = TF.crop(im, top, left, h, w)

        # -------- interpolating transforms (single combined affine) --------
        interp = False
        if self.random_apply('rotation'):
            interp = True
            applied = True
            rot = self.rng.uniform(-self.cfg.aug_max_rotation, self.cfg.aug_max_rotation)
        else:
            rot = 0.
        if self.random_apply('shearing'):
            interp = True
            applied = True
            shear_x = self.rng.uniform(-self.cfg.aug_max_shearing_x, self.cfg.aug_max_shearing_x)
            shear_y = self.rng.uniform(-self.cfg.aug_max_shearing_y, self.cfg.aug_max_shearing_y)
        else:
            shear_x, shear_y = 0., 0.
        if self.random_apply('scaling'):
            interp = True
            applied = True
            scale = self.rng.uniform(1 - self.cfg.aug_max_scaling, 1 + self.cfg.aug_max_scaling)
        else:
            scale = 1.

        if interp:
            h, w = im.shape[-2:]
            pad = self._get_affine_padding_size(im, rot, scale, (shear_x, shear_y))
            im = TF.pad(im, padding=pad, padding_mode='reflect')
            im = TF.affine(im,
                           angle=rot,
                           scale=scale,
                           shear=(shear_x, shear_y),
                           translate=[0, 0],
                           interpolation=TF.InterpolationMode.BILINEAR)
            im = TF.center_crop(im, (h, w))

        if max_output_size is not None:
            im = im[..., :max_output_size[0], :max_output_size[1]]

        im = _complex_channel_last(im)  # (C, H, W, 2)
        return im, applied

    @staticmethod
    def _get_affine_padding_size(im, angle, scale, shear):
        h, w = im.shape[-2:]
        corners = [[-h / 2, -w / 2, 1.], [-h / 2, w / 2, 1.], [h / 2, w / 2, 1.], [h / 2, -w / 2, 1.]]
        mx = torch.tensor(
            TF._get_inverse_affine_matrix([0.0, 0.0], -angle, [0, 0], scale, [-s for s in shear])
        ).reshape(2, 3)
        corners = torch.cat([torch.tensor(c).reshape(3, 1) for c in corners], dim=1)
        tr_corners = torch.matmul(mx, corners)
        all_corners = torch.cat([tr_corners, corners[:2, :]], dim=1)
        bounding_box = all_corners.amax(dim=1) - all_corners.amin(dim=1)
        px = torch.clip(torch.floor((bounding_box[0] - h) / 2), min=0.0, max=h - 1)
        py = torch.clip(torch.floor((bounding_box[1] - w) / 2), min=0.0, max=w - 1)
        return int(py.item()), int(px.item())

    @staticmethod
    def _get_translate_padding_and_crop(im, translation):
        t_x, t_y = translation
        h, w = im.shape[-2:]
        pad = [0, 0, 0, 0]
        if t_x >= 0:
            pad[3] = min(t_x, h - 1)
            top = pad[3]
        else:
            pad[1] = min(-t_x, h - 1)
            top = 0
        if t_y >= 0:
            pad[0] = min(t_y, w - 1)
            left = 0
        else:
            pad[2] = min(-t_y, w - 1)
            left = pad[2]
        return pad, top, left


class DataAugmentor:
    """Scheduling + orchestration over the adjacent-slice k-space stack."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.aug_on = cfg.aug_on
        self.pipeline = AugmentationPipeline(cfg) if self.aug_on else None
        # shared across fork() workers so set_epoch() from the main process is seen
        self._epoch = torch.zeros(1, dtype=torch.long)
        self._epoch.share_memory_()

    def set_epoch(self, epoch):
        self._epoch[0] = int(epoch)

    def _cur_epoch(self):
        return int(self._epoch[0].item())

    def schedule_p(self):
        D = self.cfg.aug_delay
        T = self.cfg.max_epochs
        t = self._cur_epoch()
        p_max = self.cfg.aug_strength
        if t < D:
            return 0.0
        if self.cfg.aug_schedule == 'constant':
            return p_max
        if self.cfg.aug_schedule == 'ramp':
            return (t - D) / (T - D) * p_max
        # exp
        c = self.cfg.aug_exp_decay / (T - D)
        return p_max / (1 - exp(-(T - D) * c)) * (1 - exp(-(t - D) * c))

    def __call__(self, kspace, num_adj_slices, target_size):
        """Augment fully-sampled adjacent k-space ``(adj*coil, H, W, 2)``.

        Returns ``(kspace_out, target_or_None, applied)``. ``target_or_None`` is a
        regenerated ``(H0, W0)`` RSS target of the center slice when a transform
        fired, else ``None`` (caller keeps the original target); ``applied`` tells
        the caller whether to drop the bbox loss term for this sample.
        """
        if not self.aug_on:
            return kspace, None, False
        p = self.schedule_p()
        self.pipeline.set_augmentation_strength(p)
        if p <= 0.0:
            return kspace, None, False

        im = ifft2c(kspace)                      # (adj*coil, H, W, 2)
        im, applied = self.pipeline.augment_image(im)
        if not applied:
            return kspace, None, False

        kspace_out = fft2c(im)
        coil = im.shape[0] // num_adj_slices
        center = num_adj_slices // 2
        center_im = im[center * coil:(center + 1) * coil]   # (coil, H, W, 2)
        target = rss_complex(center_im)                     # (H, W)
        target = _center_crop_pad(target, target_size[0], target_size[1])
        return kspace_out, target, True


def _aug_cfg_from_args(args):
    """Build an augmentation config namespace from the CLI args (with defaults)."""
    g = lambda name, default: getattr(args, name, default)
    return SimpleNamespace(
        aug_on=g("aug_on", False),
        aug_schedule=g("aug_schedule", "exp"),
        aug_delay=g("aug_delay", 0),
        aug_strength=g("aug_strength", 0.55),
        aug_exp_decay=g("aug_exp_decay", 5.0),
        max_epochs=g("num_epochs", 50),
        seed=g("seed", None),
        aug_weight_translation=g("aug_weight_translation", 1.0),
        aug_weight_rotation=g("aug_weight_rotation", 0.5),
        aug_weight_scaling=g("aug_weight_scaling", 1.0),
        aug_weight_shearing=g("aug_weight_shearing", 1.0),
        aug_weight_rot90=g("aug_weight_rot90", 0.0),   # disabled: changes H/W
        aug_weight_fliph=g("aug_weight_fliph", 0.5),
        aug_weight_flipv=g("aug_weight_flipv", 0.5),
        aug_max_translation_x=g("aug_max_translation_x", 0.125),
        aug_max_translation_y=g("aug_max_translation_y", 0.08),
        aug_max_rotation=g("aug_max_rotation", 180.0),
        aug_max_shearing_x=g("aug_max_shearing_x", 15.0),
        aug_max_shearing_y=g("aug_max_shearing_y", 15.0),
        aug_max_scaling=g("aug_max_scaling", 0.25),
    )


def build_augmentor(args):
    """Return a DataAugmentor if augmentation is enabled, else None."""
    cfg = _aug_cfg_from_args(args)
    if not cfg.aug_on:
        return None
    return DataAugmentor(cfg)
