import unittest

import torch
from torch import nn

from medsam_mica.config import PatchSpec
from medsam_mica.patching import SegmentationPatcher


class TinySegmentationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Linear(2, 2, bias=False)
        self.head = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.feature.weight.copy_(torch.eye(2))
            self.head.weight.copy_(torch.tensor([[10.0, -10.0]]))

    def forward(self, x):
        hidden = self.feature(x)
        return self.head(hidden).view(-1, 1, 1, 1)


class PatchingTests(unittest.TestCase):
    def test_clean_feature_patch_rescues_dice(self):
        model = TinySegmentationModel()
        patcher = SegmentationPatcher(model, forward_fn=model.forward)
        clean = torch.tensor([[1.0, 0.0]])
        corrupt = torch.tensor([[0.0, 1.0]])
        target = torch.ones(1, 1, 1, 1)
        measurements = patcher.measure(
            [PatchSpec(module_name="feature")],
            clean_args=(clean,),
            corrupt_args=(corrupt,),
            target_mask=target,
        )
        self.assertEqual(len(measurements), 1)
        self.assertLess(measurements[0].baseline_dice, measurements[0].patched_dice)
        self.assertGreater(measurements[0].delta_dice, 0.9)


if __name__ == "__main__":
    unittest.main()
