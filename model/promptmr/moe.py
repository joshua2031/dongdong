"""Acceleration-routed PromptMR expert wrapper used by the fixed evaluator."""

import torch


FORMAT = "promptmr_acceleration_moe_v1"


class PromptMRAccelerationMoE(torch.nn.Module):
    """Route each sample to its acc4 or acc8 PromptMR expert from mask density."""

    def __init__(self, acc4_model, acc8_model, threshold=6.0):
        super().__init__()
        self.acc4_model = acc4_model
        self.acc8_model = acc8_model
        self.threshold = float(threshold)
        net = getattr(acc4_model, "net", acc4_model)
        self.num_adj_slices = int(getattr(net, "num_adj_slices", 1))

    def forward(self, kspace, mask):
        # Challenge evaluation is batch=1, but keep sample order correct for any
        # batch size. Repeated mask dimensions cancel in total/sampled density.
        flat_mask = mask.reshape(mask.shape[0], -1).float()
        acceleration = flat_mask.shape[1] / flat_mask.sum(dim=1).clamp_min(1.0)
        outputs = []
        for i in range(kspace.shape[0]):
            expert = (
                self.acc4_model
                if acceleration[i].item() <= self.threshold
                else self.acc8_model
            )
            outputs.append(expert(kspace[i:i + 1], mask[i:i + 1]))
        return torch.cat(outputs, dim=0)

    def forward_acceleration(self, kspace, mask, acceleration):
        """Fast batch-1 route when acceleration was computed during untimed prep."""
        expert = self.acc4_model if acceleration <= self.threshold else self.acc8_model
        return expert(kspace, mask)
