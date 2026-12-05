import unittest

import torch

from src.loss.heatmap_loss import HeatmapLoss
from src.model.landmark_heatmap import heatmap_peaks


class TestHeatmapCoordinates(unittest.TestCase):
    def test_gaussian_target_and_peak_use_xy_order_on_rectangular_grid(self):
        points = torch.tensor([[0.25, 0.75, 1.0, 0.0]])
        # At uniform logits, the most negative gradient is the target peak.
        logits = torch.zeros(1, 2, 5, 9, requires_grad=True)
        loss = HeatmapLoss()(logits, points)["loss"]
        loss.backward()
        self.assertEqual(logits.grad.flatten(2).argmin(-1).tolist(), [[29, 8]])
        torch.testing.assert_close(heatmap_peaks(-logits.grad), points)
