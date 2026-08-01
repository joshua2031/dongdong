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
  * Bounding boxes are carried through the exact 640x368 image transform and
    final 384x384 crop/pad.  Transform parameters are sampled and checked on
    inexpensive per-box masks before the costly coil-image IFFT.  If every box
    cannot be retained in full (or becomes too small for the 7x7 SSIM window),
    a new transform is sampled; after a bounded number of failures the original
    sample is returned unaugmented.
  * The scheduling epoch is stored in a shared tensor so DataLoader worker
    processes (fork) observe ``set_epoch`` updates from the main process.
  * Each sample's RNG is derived from ``(run seed, epoch, filename, slice)`` so
    augmentation is invariant to worker assignment, prefetch timing, and resume.

Reference schedule (exp): p(t<D)=0, else
    p(t) = p_max/(1-e^{-c}) * (1 - e^{-c (t-D)/(T-D)}),  c = aug_exp_decay.
Knee defaults: p_max=0.55, c=5, D=0, T=aug_schedule_epochs (or num_epochs).
"""

from dataclasses import dataclass
import hashlib
from math import exp
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from fastmri import fft2c, ifft2c, rss_complex


_BBOX_SSIM_MIN_SIZE = 7


@dataclass(frozen=True)
class TransformParams:
    """One sampled geometric transform, shared by images and annotations."""

    fliph: bool = False
    flipv: bool = False
    rot90_k: int = 0
    translation: tuple = (0, 0)
    rotation: float = 0.0
    scale: float = 1.0
    shear: tuple = (0.0, 0.0)

    @property
    def applied(self):
        return (
            self.fliph
            or self.flipv
            or self.rot90_k != 0
            or self.translation != (0, 0)
            or self.rotation != 0.0
            or self.scale != 1.0
            or self.shear != (0.0, 0.0)
        )

    @property
    def interpolating(self):
        return self.rotation != 0.0 or self.scale != 1.0 or self.shear != (0.0, 0.0)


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

    def sample_transform(self, image_shape):
        """Sample parameters without touching the expensive coil-image tensor."""
        h, w = int(image_shape[0]), int(image_shape[1])
        fliph = self.random_apply('fliph')
        flipv = self.random_apply('flipv')
        rot90_k = int(self.rng.randint(1, 4)) if self.random_apply('rot90') else 0

        # rot90 is disabled for this rectangular dataset.  Keep the dimensions
        # correct nevertheless so the sampler remains internally consistent.
        th, tw = (w, h) if rot90_k % 2 else (h, w)
        if self.random_apply('translation'):
            t_x = int(self.rng.uniform(
                -self.cfg.aug_max_translation_x,
                self.cfg.aug_max_translation_x,
            ) * th)
            t_y = int(self.rng.uniform(
                -self.cfg.aug_max_translation_y,
                self.cfg.aug_max_translation_y,
            ) * tw)
            translation = (t_x, t_y)
        else:
            translation = (0, 0)

        rotation = float(self.rng.uniform(
            -self.cfg.aug_max_rotation,
            self.cfg.aug_max_rotation,
        )) if self.random_apply('rotation') else 0.0
        if self.random_apply('shearing'):
            shear = (
                float(self.rng.uniform(-self.cfg.aug_max_shearing_x, self.cfg.aug_max_shearing_x)),
                float(self.rng.uniform(-self.cfg.aug_max_shearing_y, self.cfg.aug_max_shearing_y)),
            )
        else:
            shear = (0.0, 0.0)
        scale = float(self.rng.uniform(
            1 - self.cfg.aug_max_scaling,
            1 + self.cfg.aug_max_scaling,
        )) if self.random_apply('scaling') else 1.0

        return TransformParams(
            fliph=fliph,
            flipv=flipv,
            rot90_k=rot90_k,
            translation=translation,
            rotation=rotation,
            scale=scale,
            shear=shear,
        )

    def augment_image(self, im, params, max_output_size=None):
        """Apply already-sampled parameters to ``(C,H,W,2)`` complex images."""
        im = _complex_channel_first(im)  # (2, C, H, W)

        if params.fliph:
            im = TF.hflip(im)
        if params.flipv:
            im = TF.vflip(im)
        if params.rot90_k:
            im = torch.rot90(im, params.rot90_k, dims=[-2, -1])
        if params.translation != (0, 0):
            h, w = im.shape[-2:]
            pad, top, left = self._get_translate_padding_and_crop(im, params.translation)
            im = TF.pad(im, padding=pad, padding_mode='reflect')
            im = TF.crop(im, top, left, h, w)

        if params.interpolating:
            h, w = im.shape[-2:]
            pad = self._get_affine_padding_size(im, params.rotation, params.scale, params.shear)
            im = TF.pad(im, padding=pad, padding_mode='reflect')
            im = TF.affine(
                im,
                angle=params.rotation,
                scale=params.scale,
                shear=params.shear,
                translate=[0, 0],
                interpolation=TF.InterpolationMode.BILINEAR,
            )
            im = TF.center_crop(im, (h, w))

        if max_output_size is not None:
            im = im[..., :max_output_size[0], :max_output_size[1]]

        return _complex_channel_last(im)  # (C, H, W, 2)

    @staticmethod
    def _target_box_masks(boxes, source_size, target_size):
        """Lift 384-space boxes back to the pre-crop coil-image canvas.

        ``_center_crop_pad`` maps 640x368 to 384x384 by cropping height and
        padding width.  This function applies the exact inverse placement to a
        separate binary mask for every valid box.  ``None`` means an annotation
        intersects a padded-only target region and therefore cannot be warped
        faithfully; the caller must keep the original, unaugmented sample.
        """
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[valid].to(dtype=torch.long, device='cpu')
        if boxes.numel() == 0:
            return torch.zeros((0, *source_size), dtype=torch.float32)

        th, tw = int(target_size[0]), int(target_size[1])
        target_masks = torch.zeros((boxes.shape[0], th, tw), dtype=torch.float32)
        for i, (x0, y0, x1, y1) in enumerate(boxes.tolist()):
            x0, x1 = max(0, x0), min(tw, x1)
            y0, y1 = max(0, y0), min(th, y1)
            if x1 <= x0 or y1 <= y0:
                return None
            target_masks[i, y0:y1, x0:x1] = 1.0

        sh, sw = int(source_size[0]), int(source_size[1])
        source_masks = torch.zeros((boxes.shape[0], sh, sw), dtype=torch.float32)
        src_y = max((sh - th) // 2, 0)
        src_x = max((sw - tw) // 2, 0)
        tgt_y = max((th - sh) // 2, 0)
        tgt_x = max((tw - sw) // 2, 0)
        copy_h, copy_w = min(sh, th), min(sw, tw)
        source_masks[:, src_y:src_y + copy_h, src_x:src_x + copy_w] = (
            target_masks[:, tgt_y:tgt_y + copy_h, tgt_x:tgt_x + copy_w]
        )

        target_count = target_masks.flatten(1).sum(dim=1)
        source_count = source_masks.flatten(1).sum(dim=1)
        if not torch.equal(target_count, source_count):
            return None
        return source_masks

    def transform_boxes(self, source_masks, params, target_size, output_rows):
        """Warp box masks and reject any transform that crops annotation pixels."""
        masks = source_masks
        if params.fliph:
            masks = TF.hflip(masks)
        if params.flipv:
            masks = TF.vflip(masks)
        if params.rot90_k:
            masks = torch.rot90(masks, params.rot90_k, dims=[-2, -1])

        if params.translation != (0, 0):
            h, w = masks.shape[-2:]
            before = masks.flatten(1).sum(dim=1)
            pad, top, left = self._get_translate_padding_and_crop(masks, params.translation)
            masks = TF.pad(masks, padding=pad, fill=0, padding_mode='constant')
            masks = TF.crop(masks, top, left, h, w)
            if not torch.equal(before, masks.flatten(1).sum(dim=1)):
                return None

        if params.interpolating:
            h, w = masks.shape[-2:]
            pad = self._get_affine_padding_size(masks, params.rotation, params.scale, params.shear)
            masks = TF.pad(masks, padding=pad, fill=0, padding_mode='constant')
            masks = TF.affine(
                masks,
                angle=params.rotation,
                scale=params.scale,
                shear=params.shear,
                translate=[0, 0],
                interpolation=TF.InterpolationMode.NEAREST,
                fill=0,
            )
            before = masks.flatten(1).sum(dim=1)
            masks = TF.center_crop(masks, (h, w))
            if not torch.equal(before, masks.flatten(1).sum(dim=1)):
                return None

        before = masks.flatten(1).sum(dim=1)
        masks = _center_crop_pad(masks, int(target_size[0]), int(target_size[1]))
        after = masks.flatten(1).sum(dim=1)
        if (after <= 0).any() or not torch.equal(before, after):
            return None

        transformed = torch.zeros_like(output_rows, dtype=torch.float32, device='cpu')
        for i in range(masks.shape[0]):
            coords = torch.nonzero(masks[i] > 0.5, as_tuple=False)
            if coords.numel() == 0:
                return None
            y0 = int(coords[:, 0].min().item())
            y1 = int(coords[:, 0].max().item()) + 1
            x0 = int(coords[:, 1].min().item())
            x1 = int(coords[:, 1].max().item()) + 1
            if (x1 - x0) < _BBOX_SSIM_MIN_SIZE or (y1 - y0) < _BBOX_SSIM_MIN_SIZE:
                return None
            transformed[i] = torch.tensor([x0, y0, x1, y1], dtype=torch.float32)

        bbox_mask = (masks > 0.5).any(dim=0).to(dtype=torch.float32)
        return bbox_mask, transformed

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

    def _set_sample_rng(self, sample_key):
        """Make augmentation independent of worker lifetime and resume history."""
        if sample_key is None or self.cfg.seed is None:
            return
        token = f"{int(self.cfg.seed)}|{self._cur_epoch()}|{sample_key[0]}|{sample_key[1]}"
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        self.pipeline.rng = np.random.RandomState(int.from_bytes(digest, "little"))

    def __call__(self, kspace, num_adj_slices, target_size, bbox_mask=None,
                 boxes=None, sample_key=None):
        """Augment fully-sampled adjacent k-space ``(adj*coil, H, W, 2)``.

        Returns ``(kspace_out, target_or_None, applied, bbox_mask, boxes)``.
        ``target_or_None`` is a
        regenerated ``(H0, W0)`` RSS target of the center slice when a transform
        fired, else ``None`` (caller keeps the original target).  When annotations
        exist, augmentation is accepted only if every transformed box remains
        intact and SSIM-valid inside the final target.
        """
        if not self.aug_on:
            return kspace, None, False, bbox_mask, boxes
        p = self.schedule_p()
        self.pipeline.set_augmentation_strength(p)
        if p <= 0.0:
            return kspace, None, False, bbox_mask, boxes

        # A sample gets the same transform for the same epoch regardless of
        # shuffle order, worker assignment, process restart, or prefetch timing.
        self._set_sample_rng(sample_key)

        source_size = (int(kspace.shape[-3]), int(kspace.shape[-2]))
        has_boxes = boxes is not None and bool(
            ((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])).any()
        )
        source_masks = None
        if has_boxes:
            source_masks = self.pipeline._target_box_masks(boxes, source_size, target_size)
            if source_masks is None:
                return kspace, None, False, bbox_mask, boxes

        params = None
        transformed_bbox = (bbox_mask, boxes)
        attempts = self.cfg.aug_bbox_retries if has_boxes else 1
        for _ in range(max(1, attempts)):
            candidate = self.pipeline.sample_transform(source_size)
            if not candidate.applied:
                # Preserve the original probability of receiving no augmentation.
                return kspace, None, False, bbox_mask, boxes
            if has_boxes:
                result = self.pipeline.transform_boxes(source_masks, candidate, target_size, boxes)
                if result is None:
                    continue
                transformed_bbox = result
            params = candidate
            break

        if params is None:
            # Every sampled transform would crop or invalidate at least one box.
            return kspace, None, False, bbox_mask, boxes

        # The expensive 45-channel FFT path runs exactly once, and only after
        # transform selection plus bbox validation have succeeded.
        im = ifft2c(kspace)                      # (adj*coil, H, W, 2)
        im = self.pipeline.augment_image(im, params)

        kspace_out = fft2c(im)
        coil = im.shape[0] // num_adj_slices
        center = num_adj_slices // 2
        center_im = im[center * coil:(center + 1) * coil]   # (coil, H, W, 2)
        target = rss_complex(center_im)                     # (H, W)
        target = _center_crop_pad(target, target_size[0], target_size[1])
        return kspace_out, target, True, transformed_bbox[0], transformed_bbox[1]


def _aug_cfg_from_args(args):
    """Build an augmentation config namespace from the CLI args (with defaults)."""
    g = lambda name, default: getattr(args, name, default)
    return SimpleNamespace(
        aug_on=g("aug_on", False),
        aug_schedule=g("aug_schedule", "exp"),
        aug_delay=g("aug_delay", 0),
        aug_strength=g("aug_strength", 0.55),
        aug_exp_decay=g("aug_exp_decay", 5.0),
        aug_bbox_retries=g("aug_bbox_retries", 8),
        # A shared-base run may stop before its experts while both phases must
        # follow one global augmentation curve (for example, T=50 with the base
        # stopping at epoch 30). Fall back to the run length for older scripts.
        max_epochs=g("aug_schedule_epochs", None) or g("num_epochs", 50),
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
