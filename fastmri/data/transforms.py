import torch


def mask_center(x: torch.Tensor, mask_from: int, mask_to: int) -> torch.Tensor:
    mask = torch.zeros_like(x)
    mask[:, :, :, mask_from:mask_to] = x[:, :, :, mask_from:mask_to]
    return mask


def batched_mask_center(
    x: torch.Tensor,
    mask_from: torch.Tensor,
    mask_to: torch.Tensor,
) -> torch.Tensor:
    if mask_from.shape != mask_to.shape:
        raise ValueError("mask_from and mask_to must match shapes.")
    if mask_from.ndim != 1:
        raise ValueError("mask_from and mask_to must have 1 dimension.")
    if mask_from.shape[0] != 1 and (
        x.shape[0] != mask_from.shape[0] or x.shape[0] != mask_to.shape[0]
    ):
        raise ValueError("mask_from and mask_to must have batch_size length.")

    if mask_from.shape[0] == 1:
        return mask_center(x, int(mask_from), int(mask_to))

    mask = torch.zeros_like(x)
    for i, (start, end) in enumerate(zip(mask_from, mask_to)):
        mask[i, :, :, start:end] = x[i, :, :, start:end]
    return mask
