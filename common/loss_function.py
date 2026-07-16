"""
Copyright (c) Facebook, Inc. and its affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    """
    SSIM loss module.
    """

    def __init__(self, win_size: int = 7, k1: float = 0.01, k2: float = 0.03):
        """
        Args:
            win_size: Window size for SSIM calculation.
            k1: k1 parameter for SSIM calculation.
            k2: k2 parameter for SSIM calculation.
        """
        super().__init__()
        self.win_size = win_size
        self.k1, self.k2 = k1, k2
        self.register_buffer("w", torch.ones(1, 1, win_size, win_size) / win_size ** 2)
        NP = win_size ** 2
        self.cov_norm = NP / (NP - 1)

    def ssim_map(self, X, Y, data_range):
        if X.dim() == 3:
            X = X.unsqueeze(1)
        if Y.dim() == 3:
            Y = Y.unsqueeze(1)
        if X.dim() != 4 or Y.dim() != 4:
            raise ValueError("SSIM expects inputs with shape (B, H, W) or (B, 1, H, W).")

        data_range = torch.as_tensor(data_range, device=X.device, dtype=X.dtype)
        if data_range.dim() == 0:
            data_range = data_range.expand(X.shape[0])
        data_range = data_range.reshape(-1, 1, 1, 1)
        if data_range.shape[0] == 1 and X.shape[0] != 1:
            data_range = data_range.expand(X.shape[0], -1, -1, -1)

        w = self.w.to(device=X.device, dtype=X.dtype)
        C1 = (self.k1 * data_range) ** 2
        C2 = (self.k2 * data_range) ** 2
        ux = F.conv2d(X, w)
        uy = F.conv2d(Y, w)
        uxx = F.conv2d(X * X, w)
        uyy = F.conv2d(Y * Y, w)
        uxy = F.conv2d(X * Y, w)
        vx = self.cov_norm * (uxx - ux * ux)
        vy = self.cov_norm * (uyy - uy * uy)
        vxy = self.cov_norm * (uxy - ux * uy)
        A1, A2, B1, B2 = (
            2 * ux * uy + C1,
            2 * vxy + C2,
            ux ** 2 + uy ** 2 + C1,
            vx + vy + C2,
        )
        D = B1 * B2
        S = (A1 * A2) / D
        return S[:, 0]

    def forward(self, X, Y, data_range):
        S = self.ssim_map(X, Y, data_range)
        return 1 - S.mean()


class CompositeReconLoss(nn.Module):
    """Foreground SSIM + bbox SSIM + a small normalized L1 stabilizer."""

    def __init__(
        self,
        full_ssim_weight: float = 1.0,
        bbox_ssim_weight: float = 1.0,
        l1_weight: float = 0.05,
        bbox_l1_boost: float = 3.0,
        foreground_threshold: float = 2e-5,
    ):
        super().__init__()
        self.ssim = SSIMLoss()
        self.full_ssim_weight = full_ssim_weight
        self.bbox_ssim_weight = bbox_ssim_weight
        self.l1_weight = l1_weight
        self.bbox_l1_boost = bbox_l1_boost
        self.foreground_threshold = foreground_threshold

    def _dilate(self, mask, iterations):
        for _ in range(iterations):
            mask = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        return mask

    def _erode(self, mask, iterations):
        for _ in range(iterations):
            mask = 1.0 - F.max_pool2d(1.0 - mask, kernel_size=3, stride=1, padding=1)
        return mask

    def _foreground_mask(self, target):
        with torch.no_grad():
            mask = (target > self.foreground_threshold).float().unsqueeze(1)
            mask = self._erode(mask, 1)
            mask = self._dilate(mask, 15)
            mask = self._erode(mask, 14)
            # NOTE: empty masks are left empty on purpose. The leaderboard metric
            # (utils/common/metrics.ssim_full) returns None and skips a slice whose
            # foreground mask is empty; filling it with 1.0 here would instead train
            # SSIM over the whole background for that slice, diverging from scoring.
            # Downstream _weighted_ssim_loss/_weighted_l1_loss already treat an
            # all-zero mask as a 0 contribution (denom filter / clamp_min), so an
            # empty mask correctly drops out of the loss.
        return mask[:, 0]

    def _match_mask(self, mask, target):
        if mask is None:
            return None
        if mask.dim() == 4 and mask.shape[1] == 1:
            mask = mask[:, 0]
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        mask = mask.to(device=target.device, dtype=target.dtype)
        if mask.shape[-2:] != target.shape[-2:]:
            mask = F.interpolate(mask.unsqueeze(1), size=target.shape[-2:], mode="nearest")[:, 0]
        return mask

    def _weighted_ssim_loss(self, output, target, data_range, weight_mask):
        weight_mask = self._match_mask(weight_mask, target)
        if weight_mask is None:
            return self.ssim(output, target, data_range)

        pad = self.ssim.win_size // 2
        masked_output = output * weight_mask
        masked_target = target * weight_mask
        ssim_map = self.ssim.ssim_map(masked_output, masked_target, data_range)
        valid_mask = weight_mask[:, pad:-pad, pad:-pad] if pad > 0 else weight_mask
        denom = valid_mask.flatten(1).sum(dim=1)
        valid = denom > 0
        if not valid.any():
            return output.new_tensor(0.0)

        per_sample = ((1.0 - ssim_map) * valid_mask).flatten(1).sum(dim=1)
        per_sample = per_sample[valid] / denom[valid].clamp_min(1.0)
        return per_sample.mean()

    def _weighted_l1_loss(self, output, target, data_range, foreground_mask, bbox_mask):
        foreground_mask = self._match_mask(foreground_mask, target)
        bbox_mask = self._match_mask(bbox_mask, target)
        weight = foreground_mask
        if bbox_mask is not None:
            weight = weight + self.bbox_l1_boost * bbox_mask

        data_range = torch.as_tensor(data_range, device=output.device, dtype=output.dtype)
        data_range = data_range.reshape(-1, 1, 1).clamp_min(1e-8)
        error = (output - target).abs() / data_range
        denom = weight.flatten(1).sum(dim=1).clamp_min(1.0)
        return ((error * weight).flatten(1).sum(dim=1) / denom).mean()

    def _bbox_ssim_loss(self, output, target, data_range, boxes):
        """Metric-faithful bounding-box SSIM loss.

        Differentiable replica of ``utils/common/metrics.ssim_bbox``: crop each
        box, take the plain mean of the (1 - SSIM) map inside the crop, and
        average over boxes (per box, not union-area weighted). Boxes smaller than
        the SSIM window in either dim are skipped, exactly like the scorer.

        ``boxes`` is ``(B, MAX_BOXES, 4)`` = (x0, y0, x1, y1); zero-padded rows are
        degenerate (< win) and thus skipped. Boxes are a TRAINING signal only —
        the model never receives them at inference.
        """
        win = self.ssim.win_size
        data_range = torch.as_tensor(data_range, device=output.device, dtype=output.dtype)
        if data_range.dim() == 0:
            data_range = data_range.expand(output.shape[0])
        total = output.new_tensor(0.0)
        count = 0
        boxes_cpu = boxes.detach().to(device="cpu", dtype=torch.long)  # one sync, indices only
        for b in range(output.shape[0]):
            dr = data_range[b]
            for k in range(boxes_cpu.shape[1]):
                x0, y0, x1, y1 = boxes_cpu[b, k].tolist()
                if (x1 - x0) < win or (y1 - y0) < win:
                    continue
                recon_crop = output[b, y0:y1, x0:x1].unsqueeze(0)   # (1, h, w)
                target_crop = target[b, y0:y1, x0:x1].unsqueeze(0)
                ssim_map = self.ssim.ssim_map(recon_crop, target_crop, dr)
                total = total + (1.0 - ssim_map).mean()
                count += 1
        if count == 0:
            return output.new_tensor(0.0)
        return total / count

    def forward(self, output, target, data_range, bbox_mask=None, boxes=None):
        foreground_mask = self._foreground_mask(target)
        loss = output.new_tensor(0.0)

        if self.full_ssim_weight:
            loss = loss + self.full_ssim_weight * self._weighted_ssim_loss(
                output,
                target,
                data_range,
                foreground_mask,
            )
        if self.bbox_ssim_weight and boxes is not None:
            loss = loss + self.bbox_ssim_weight * self._bbox_ssim_loss(
                output,
                target,
                data_range,
                boxes,
            )
        if self.l1_weight:
            loss = loss + self.l1_weight * self._weighted_l1_loss(
                output,
                target,
                data_range,
                foreground_mask,
                bbox_mask,
            )
        return loss
