import unittest
from types import SimpleNamespace

import torch

try:
    from data.mri_augment import (
        AugmentationPipeline,
        DataAugmentor,
        TransformParams,
        _aug_cfg_from_args,
    )
except (ImportError, RuntimeError) as exc:  # torchvision is installed on the GPU server
    AugmentationPipeline = None
    DataAugmentor = None
    TransformParams = None
    _aug_cfg_from_args = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _config():
    return SimpleNamespace(
        aug_on=True,
        aug_schedule="exp",
        aug_delay=0,
        aug_strength=0.5,
        aug_exp_decay=5.0,
        aug_bbox_retries=8,
        max_epochs=50,
        aug_weight_translation=1.0,
        aug_weight_rotation=0.5,
        aug_weight_scaling=1.0,
        aug_weight_shearing=1.0,
        aug_weight_rot90=0.0,
        aug_weight_fliph=0.5,
        aug_weight_flipv=0.5,
        aug_max_translation_x=0.125,
        aug_max_translation_y=0.08,
        aug_max_rotation=180.0,
        aug_max_shearing_x=15.0,
        aug_max_shearing_y=15.0,
        aug_max_scaling=0.25,
        seed=430,
    )


@unittest.skipIf(AugmentationPipeline is None, f"MRAugment dependencies unavailable: {_IMPORT_ERROR}")
class BBoxTransformTest(unittest.TestCase):
    source_size = (640, 368)
    target_size = (384, 384)

    def setUp(self):
        self.pipeline = AugmentationPipeline(_config())
        self.rows = torch.zeros((32, 4), dtype=torch.float32)
        self.rows[0] = torch.tensor([50, 100, 80, 140], dtype=torch.float32)
        self.source_masks = self.pipeline._target_box_masks(
            self.rows, self.source_size, self.target_size
        )

    def _box(self, params):
        result = self.pipeline.transform_boxes(
            self.source_masks, params, self.target_size, self.rows
        )
        self.assertIsNotNone(result)
        mask, boxes = result
        self.assertEqual(tuple(mask.shape), self.target_size)
        self.assertTrue((boxes[0, :2] >= 0).all())
        self.assertTrue((boxes[0, 2:] <= 384).all())
        return boxes[0].to(dtype=torch.long)

    def test_horizontal_flip(self):
        box = self._box(TransformParams(fliph=True))
        self.assertTrue(torch.equal(box, torch.tensor([304, 100, 334, 140])))

    def test_vertical_flip(self):
        box = self._box(TransformParams(flipv=True))
        self.assertTrue(torch.equal(box, torch.tensor([50, 244, 80, 284])))

    def test_translation_inside_crop(self):
        box = self._box(TransformParams(translation=(10, 5)))
        self.assertTrue(torch.equal(box, torch.tensor([55, 90, 85, 130])))

    def test_translation_outside_crop_is_rejected(self):
        rows = torch.zeros((32, 4), dtype=torch.float32)
        rows[0] = torch.tensor([50, 0, 80, 40], dtype=torch.float32)
        masks = self.pipeline._target_box_masks(rows, self.source_size, self.target_size)
        result = self.pipeline.transform_boxes(
            masks, TransformParams(translation=(80, 0)), self.target_size, rows
        )
        self.assertIsNone(result)

    def test_centered_affine_box_remains_valid(self):
        rows = torch.zeros((32, 4), dtype=torch.float32)
        rows[0] = torch.tensor([160, 160, 224, 224], dtype=torch.float32)
        masks = self.pipeline._target_box_masks(rows, self.source_size, self.target_size)
        params = TransformParams(rotation=27.0, scale=0.9, shear=(8.0, -5.0))
        result = self.pipeline.transform_boxes(masks, params, self.target_size, rows)
        self.assertIsNotNone(result)
        _, boxes = result
        x0, y0, x1, y1 = boxes[0].tolist()
        self.assertTrue(0 <= x0 < x1 <= 384)
        self.assertTrue(0 <= y0 < y1 <= 384)

    def test_sample_epoch_rng_is_restart_stable(self):
        augmentor = DataAugmentor(_config())
        augmentor.set_epoch(30)
        augmentor._set_sample_rng(("knee_acc4_1.h5", 7))
        first = augmentor.pipeline.sample_transform(self.source_size)
        augmentor.pipeline.rng.uniform(size=100)  # disturb mutable worker history
        augmentor._set_sample_rng(("knee_acc4_1.h5", 7))
        resumed = augmentor.pipeline.sample_transform(self.source_size)
        self.assertEqual(first, resumed)

    def test_global_schedule_horizon_overrides_base_run_length(self):
        cfg = _aug_cfg_from_args(SimpleNamespace(
            num_epochs=30,
            aug_schedule_epochs=50,
        ))
        self.assertEqual(cfg.max_epochs, 50)

    def test_schedule_continues_across_epoch_30_fork(self):
        cfg = _config()

        base = DataAugmentor(cfg)
        base.set_epoch(29)
        p29 = base.schedule_p()

        expert = DataAugmentor(cfg)
        expert.set_epoch(30)
        p30 = expert.schedule_p()

        self.assertAlmostEqual(p29, 0.475694, places=5)
        self.assertAlmostEqual(p30, 0.478329, places=5)
        self.assertGreater(p30, p29)


if __name__ == '__main__':
    unittest.main()
