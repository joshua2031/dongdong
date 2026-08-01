"""Deterministic data samplers for restart-stable epoch ordering."""

import torch
from torch.utils.data import Sampler


class EpochRandomSampler(Sampler):
    """Shuffle deterministically from ``(base_seed, epoch)``.

    Unlike a mutable generator, this produces the same order for epoch N whether
    epochs 0..N-1 ran in the current process or training resumed at epoch N.
    """

    def __init__(self, data_source, seed):
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(len(self.data_source), generator=generator).tolist())

    def __len__(self):
        return len(self.data_source)
