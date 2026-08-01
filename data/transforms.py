import numpy as np
import torch
import json

# Max annotation boxes per slice carried to the loss (zero-padded so it collates).
# Boxes are used ONLY by the training loss; the model never sees them at inference.
MAX_BOXES = 32

def to_tensor(data):
    """
    Convert numpy array to PyTorch tensor. For complex arrays, the real and imaginary parts
    are stacked along the last dimension.
    Args:
        data (np.array): Input numpy array
    Returns:
        torch.Tensor: PyTorch version of data
    """
    return torch.from_numpy(data)

class DataTransform:
    def __init__(self, isforward, max_key, augmentor=None, num_adj_slices=1):
        self.isforward = isforward
        self.max_key = max_key
        self.augmentor = augmentor          # MRAugment DataAugmentor (train only) or None
        self.num_adj_slices = num_adj_slices

    def _parse_annotations(self, attrs):
        annotations = attrs.get("annotations", "{}") if isinstance(attrs, dict) else "{}"
        if isinstance(annotations, bytes):
            annotations = annotations.decode("utf-8")
        if isinstance(annotations, np.ndarray):
            annotations = annotations.item()
        if not annotations:
            return {}
        if isinstance(annotations, dict):
            return annotations
        try:
            return json.loads(annotations)
        except (TypeError, json.JSONDecodeError):
            return {}

    def _bbox_mask(self, target, attrs, slice_idx, annotations=None):
        mask = torch.zeros_like(target, dtype=torch.float32)
        annotations = self._parse_annotations(attrs) if annotations is None else annotations
        boxes = annotations.get(str(int(slice_idx)), [])
        height, width = target.shape[-2:]

        for box in boxes:
            x0 = max(0, int(np.floor(float(box.get("x", 0)))))
            y0 = max(0, int(np.floor(float(box.get("y", 0)))))
            x1 = min(width, int(np.ceil(float(box.get("x", 0)) + float(box.get("width", 0)))))
            y1 = min(height, int(np.ceil(float(box.get("y", 0)) + float(box.get("height", 0)))))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 1.0

        return mask

    def _bbox_boxes(self, target, attrs, slice_idx, annotations=None):
        """Per-box (x0,y0,x1,y1) coords, clamped exactly like the scorer's ssim_bbox.

        Returned as a fixed (MAX_BOXES, 4) tensor (zero-padded) so it collates; the
        loss skips zero/degenerate rows (< SSIM window) just like the metric.
        """
        boxes_t = torch.zeros((MAX_BOXES, 4), dtype=torch.float32)
        annotations = self._parse_annotations(attrs) if annotations is None else annotations
        box_list = annotations.get(str(int(slice_idx)), [])
        height, width = target.shape[-2:]
        n = 0
        for box in box_list:
            if n >= MAX_BOXES:
                break
            # match utils/common/metrics.ssim_bbox exactly (int coords, clamp to image)
            x0 = max(0, int(box.get("x", 0)))
            y0 = max(0, int(box.get("y", 0)))
            x1 = min(int(width), int(box.get("x", 0)) + int(box.get("width", 0)))
            y1 = min(int(height), int(box.get("y", 0)) + int(box.get("height", 0)))
            if x1 > x0 and y1 > y0:
                boxes_t[n] = torch.tensor([x0, y0, x1, y1], dtype=torch.float32)
                n += 1
        return boxes_t

    def __call__(self, mask, input, target, attrs, fname, slice):
        if not self.isforward:
            target = to_tensor(target)
            maximum = attrs[self.max_key]
            annotations = self._parse_annotations(attrs)
            bbox_mask = self._bbox_mask(target, attrs, slice, annotations)
            boxes = self._bbox_boxes(target, attrs, slice, annotations)
        else:
            target = -1
            maximum = -1
            bbox_mask = torch.zeros(1, 1, dtype=torch.float32)
            boxes = torch.zeros((MAX_BOXES, 4), dtype=torch.float32)
        # input: fully-sampled k-space (adj*coil, 640, 368) complex; mask: (368,)
        # Build real/imag k-space FIRST (no masking yet) so MRAugment can operate
        # on the fully-sampled data, then undersample with the fixed column mask.
        kspace = to_tensor(input)
        # kspace: (adj*coil, 640, 368, 2)
        kspace = torch.stack((kspace.real, kspace.imag), dim=-1)

        # MRAugment (train only): augment fully-sampled k-space, regenerate the
        # center-slice target, and carry every annotation through the same spatial
        # transform.  If a valid final 384x384 bbox cannot be retained, the
        # augmentor returns this sample unchanged.
        if (not self.isforward) and self.augmentor is not None:
            kspace, aug_target, applied, aug_bbox_mask, aug_boxes = self.augmentor(
                kspace,
                self.num_adj_slices,
                target.shape,
                bbox_mask=bbox_mask,
                boxes=boxes,
                sample_key=(fname, int(slice)),
            )
            if applied:
                target = aug_target
                bbox_mask = aug_bbox_mask
                boxes = aug_boxes

        # undersample with the fixed column mask -> mask (1, 1, W, 1)
        mask = torch.from_numpy(mask.reshape(1, 1, kspace.shape[-2], 1).astype(np.float32))
        kspace = kspace * mask
        mask = mask.byte()
        return mask, kspace, target, maximum, bbox_mask, boxes, fname, slice
