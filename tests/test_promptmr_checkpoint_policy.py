import unittest
from types import SimpleNamespace

from model.promptmr.promptmr import build_promptmr_model


def _args(**overrides):
    values = {
        "pmr_n_feat0": 4,
        "pmr_sens_n_feat0": 2,
        "pmr_cascades": 2,
        "pmr_adj_slices": 3,
        "pmr_n_history": 0,
        "pmr_n_buffer": 4,
        "pmr_use_ca": False,
        "pmr_no_adaptive_input": False,
        "pmr_learnable_prompt": False,
        "pmr_sens_checkpoint": True,
        "pmr_sens_chunk": 2,
        "pmr_no_sens_per_coil": False,
        "pmr_no_sens_outer_checkpoint": False,
        "pmr_uncheckpoint_last": 0,
        "use_checkpoint": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class PromptMRCheckpointPolicyTest(unittest.TestCase):
    def test_selective_policy_does_not_change_state_dict(self):
        legacy = build_promptmr_model(_args())
        selective = build_promptmr_model(
            _args(pmr_no_sens_outer_checkpoint=True, pmr_uncheckpoint_last=1)
        )

        self.assertTrue(legacy.checkpoint_sens_outer)
        self.assertEqual(legacy.uncheckpoint_last, 0)
        self.assertFalse(selective.checkpoint_sens_outer)
        self.assertEqual(selective.uncheckpoint_last, 1)
        self.assertTrue(selective.net.sens_net.sens_per_coil_ckpt)
        self.assertEqual(list(legacy.state_dict()), list(selective.state_dict()))
        for key, tensor in legacy.state_dict().items():
            self.assertEqual(tensor.shape, selective.state_dict()[key].shape)

    def test_uncheckpoint_count_is_validated(self):
        for invalid in (-1, 3):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "pmr-uncheckpoint-last"):
                    build_promptmr_model(_args(pmr_uncheckpoint_last=invalid))


if __name__ == "__main__":
    unittest.main()
