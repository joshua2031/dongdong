import unittest

import torch

from model.promptmr.moe import PromptMRAccelerationMoE


class ConstantExpert(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(float(value)))

    def forward(self, kspace, mask):
        return self.anchor.expand(kspace.shape[0], 2, 2)


class PromptMRMoERoutingTest(unittest.TestCase):
    def setUp(self):
        self.model = PromptMRAccelerationMoE(ConstantExpert(4), ConstantExpert(8))
        self.kspace = torch.zeros(2, 1, 2, 2, 2)

    def test_mask_density_routes_acc4_and_acc8(self):
        mask = torch.zeros(2, 1, 1, 8, 1)
        mask[0, 0, 0, 0, 0] = 1
        mask[0, 0, 0, 4, 0] = 1  # 8 / 2 = acceleration 4
        mask[1, 0, 0, 0, 0] = 1  # 8 / 1 = acceleration 8
        output = self.model(self.kspace, mask)
        self.assertTrue(torch.equal(output[0], torch.full((2, 2), 4.0)))
        self.assertTrue(torch.equal(output[1], torch.full((2, 2), 8.0)))

    def test_precomputed_route(self):
        output4 = self.model.forward_acceleration(self.kspace[:1], torch.ones(1), 4.0)
        output8 = self.model.forward_acceleration(self.kspace[:1], torch.ones(1), 8.0)
        self.assertTrue(torch.equal(output4, torch.full((1, 2, 2), 4.0)))
        self.assertTrue(torch.equal(output8, torch.full((1, 2, 2), 8.0)))


if __name__ == "__main__":
    unittest.main()
