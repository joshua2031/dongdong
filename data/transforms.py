import numpy as np
import torch
import json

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
    def __init__(self, isforward, max_key):
        self.isforward = isforward
        self.max_key = max_key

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

    def _bbox_mask(self, target, attrs, slice_idx):
        mask = torch.zeros_like(target, dtype=torch.float32)
        annotations = self._parse_annotations(attrs)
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

    def __call__(self, mask, input, target, attrs, fname, slice):
        if not self.isforward:
            target = to_tensor(target)
            maximum = attrs[self.max_key]
            bbox_mask = self._bbox_mask(target, attrs, slice)
        else:
            target = -1
            maximum = -1
            bbox_mask = torch.zeros(1, 1, dtype=torch.float32)
        # input: (15, 640, 368)
        # mask: (368,)
        kspace = to_tensor(input * mask)
        # kspace: (15, 640, 368, 2)
        kspace = torch.stack((kspace.real, kspace.imag), dim=-1)
        # mask : (coil, H, W, 2) = (1, 1, 368, 1)
        mask = torch.from_numpy(mask.reshape(1, 1, kspace.shape[-2], 1).astype(np.float32)).byte()
        return mask, kspace, target, maximum, bbox_mask, fname, slice
