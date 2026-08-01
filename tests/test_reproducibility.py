import copy
import random
import unittest

import numpy as np
import torch

from common.reproducibility import capture_rng_state, restore_rng_state, seed_everything
from data.samplers import EpochRandomSampler


class ReproducibilityTest(unittest.TestCase):
    def test_rng_round_trip(self):
        seed_everything(430)
        state = capture_rng_state()
        expected = (
            random.random(),
            float(np.random.rand()),
            torch.rand(4),
        )
        random.random()
        np.random.rand()
        torch.rand(4)
        self.assertTrue(restore_rng_state(state))
        actual = (
            random.random(),
            float(np.random.rand()),
            torch.rand(4),
        )
        self.assertEqual(expected[0], actual[0])
        self.assertEqual(expected[1], actual[1])
        self.assertTrue(torch.equal(expected[2], actual[2]))

    def test_epoch_sampler_is_restart_stable(self):
        dataset = list(range(100))
        uninterrupted = EpochRandomSampler(dataset, seed=430)
        uninterrupted.set_epoch(30)
        order_a = list(uninterrupted)

        resumed = EpochRandomSampler(dataset, seed=430)
        resumed.set_epoch(30)
        order_b = list(resumed)
        self.assertEqual(order_a, order_b)

        resumed.set_epoch(31)
        self.assertNotEqual(order_a, list(resumed))

    def test_epoch_boundary_resume_matches_uninterrupted_training(self):
        def build():
            model = torch.nn.Sequential(
                torch.nn.Linear(4, 8),
                torch.nn.Dropout(p=0.25),
                torch.nn.Linear(8, 1),
            )
            return model, torch.optim.AdamW(model.parameters(), lr=1e-3)

        dataset = list(range(12))

        def run_epoch(model, optimizer, epoch):
            sampler = EpochRandomSampler(dataset, seed=430)
            sampler.set_epoch(epoch)
            model.train()
            for index in sampler:
                x = torch.tensor([[index, index + 1, index + 2, index + 3]], dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                model(x).square().mean().backward()
                optimizer.step()

        seed_everything(430)
        model, optimizer = build()
        run_epoch(model, optimizer, 0)
        run_epoch(model, optimizer, 1)
        checkpoint = {
            "model": copy.deepcopy(model.state_dict()),
            "optimizer": copy.deepcopy(optimizer.state_dict()),
            "rng": capture_rng_state(),
        }
        run_epoch(model, optimizer, 2)
        expected = copy.deepcopy(model.state_dict())

        # A new process would seed/build first, then load checkpoint and restore
        # RNG immediately before constructing its epoch-2 data iterator.
        seed_everything(430)
        resumed_model, resumed_optimizer = build()
        resumed_model.load_state_dict(checkpoint["model"])
        resumed_optimizer.load_state_dict(checkpoint["optimizer"])
        restore_rng_state(checkpoint["rng"])
        run_epoch(resumed_model, resumed_optimizer, 2)

        for key, tensor in expected.items():
            self.assertTrue(torch.equal(tensor, resumed_model.state_dict()[key]), key)


if __name__ == "__main__":
    unittest.main()
