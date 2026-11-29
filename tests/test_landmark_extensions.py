import unittest

import torch

from src.model.landmark_net import LandmarkNet
from src.transforms import landmark_geometry


class GeometryTests(unittest.TestCase):
    def sample(self):
        image = torch.zeros(3, 20, 40)
        image[:, 5, 10] = 1
        image[:, 10, 30] = 1
        return dict(
            image=image,
            landmarks=torch.tensor([0.2625, 0.275, 0.7625, 0.525]),
            orig_size=torch.tensor([400.0, 100.0]),
            px_per_mm=torch.tensor(20.0),
            wl_mm=torch.tensor((200**2 + 25**2) ** 0.5 / 20),
        )

    def test_flip_aligns_pixels_and_reorders_points(self):
        sample = self.sample()
        result = landmark_geometry.RandomLandmarkGeometry(flip_p=1, translate=0)(sample)
        torch.testing.assert_close(result["image"], sample["image"].flip(-1))
        torch.testing.assert_close(
            result["landmarks"], torch.tensor([0.2375, 0.525, 0.7375, 0.275])
        )

    def test_translation_preserves_length_and_keeps_points_visible(self):
        transform = landmark_geometry.RandomLandmarkGeometry(flip_p=0, translate=0.2)
        torch.manual_seed(7)
        moved = False
        for _ in range(30):
            sample = self.sample()
            result = transform(sample)
            points = result["landmarks"].reshape(2, 2)
            length = torch.linalg.vector_norm(
                (points[1] - points[0]) * sample["orig_size"]
            )
            torch.testing.assert_close(length / sample["px_per_mm"], sample["wl_mm"])
            self.assertTrue(((points >= 0) & (points <= 1)).all())
            for x, y in points:
                self.assertEqual(result["image"][0, int(y * 20), int(x * 40)].item(), 1)
            moved |= not torch.equal(result["landmarks"], sample["landmarks"])
        self.assertTrue(moved)


class ModelTests(unittest.TestCase):
    def test_deeper_head_supports_backprop_and_bounded_coordinates(self):
        model = LandmarkNet(backbone="resnet18", pretrained=False, hidden_dims=[64, 32])
        output = model(torch.randn(2, 3, 64, 64))["pred_landmarks"]
        self.assertEqual(output.shape, (2, 4))
        self.assertTrue(((output >= 0) & (output <= 1)).all())
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.head.parameters()))

    def test_default_head_keeps_checkpoint_keys(self):
        model = LandmarkNet(backbone="resnet18", pretrained=False)
        self.assertEqual(set(model.head.state_dict()), {"1.weight", "1.bias"})


class AlternativeModelTests(unittest.TestCase):
    def test_efficientnet_predicts_landmarks_and_trains(self):
        model = LandmarkNet(backbone="efficientnet_b0", pretrained=False)
        output = model(torch.randn(2, 3, 64, 64))["pred_landmarks"]
        self.assertEqual(output.shape, (2, 4))
        self.assertTrue(((output >= 0) & (output <= 1)).all())
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
