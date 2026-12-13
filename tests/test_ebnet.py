import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.model.ebnet import EBNet
from src.trainer.base_trainer import BaseTrainer


class EBNetTests(unittest.TestCase):
    def test_train_and_inference_use_the_same_geometry(self):
        configs = Path(__file__).resolve().parents[1] / "src/configs"
        with initialize_config_dir(config_dir=str(configs), version_base=None):
            for overrides, size, features in (
                ([], (192, 256), 91264),
                (["model.input_size=[96,128]"], (96, 128), 21120),
            ):
                train = compose("ant_landmarks_ebnet", overrides=overrides)
                infer = compose("inference_ant_ebnet", overrides=overrides)
                self.assertEqual(train.model, infer.model)
                self.assertEqual(train.img_size, infer.img_size)
                self.assertEqual(train.img_size, size[1])
                rgb = torch.rand(3, train.img_size, train.img_size)
                for cfg, part in (
                    (train, "train"),
                    (train, "inference"),
                    (infer, "inference"),
                ):
                    transform = instantiate(
                        cfg.transforms.instance_transforms[part].image
                    )
                    self.assertEqual(transform(rgb).shape, (1, *size))
                # Check the original dense layer without allocating its 91M weights.
                with torch.device("meta"):
                    model = instantiate(infer.model)
                    self.assertEqual(model.head[1].in_features, features)
                    pred = model(image=torch.empty(2, 1, *size))["pred_landmarks"]
                    self.assertEqual(pred.shape, (2, 4))

    def test_centered_outputs_and_gradients(self):
        model = EBNet(input_size=(24, 32))
        with torch.no_grad():
            output = model(image=torch.zeros(1, 1, 24, 32))["pred_landmarks"]
            torch.testing.assert_close(output, torch.full((1, 4), 0.5))
        pred = model(image=torch.rand(2, 1, 24, 32))["pred_landmarks"]
        pred.square().mean().backward()
        for param in model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_compact_best_preserves_weights_and_numbered_checkpoint(self):
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.model = torch.nn.Linear(2, 4)
        trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
        trainer.lr_scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, 1)
        trainer.config = OmegaConf.create(
            {
                "trainer": {"best_weights_only": True},
                "writer": {"log_checkpoints": False},
            }
        )
        trainer.cfg_trainer = trainer.config.trainer
        trainer.logger = Mock()
        trainer.mnt_best = 0.1
        trainer.device = "cpu"
        with tempfile.TemporaryDirectory() as directory:
            trainer.checkpoint_dir = Path(directory)
            trainer._save_checkpoint(1, save_best=True)
            best = trainer.checkpoint_dir / "model_best.pth"
            checkpoint = torch.load(best, weights_only=False)
            self.assertNotIn("optimizer", checkpoint)
            self.assertNotIn("lr_scheduler", checkpoint)
            torch.testing.assert_close(
                checkpoint["state_dict"], trainer.model.state_dict()
            )
            with self.assertRaisesRegex(ValueError, "inference weights"):
                trainer._resume_checkpoint(best)
            numbered = torch.load(
                trainer.checkpoint_dir / "checkpoint-epoch1.pth", weights_only=False
            )
            self.assertIn("optimizer", numbered)
            self.assertIn("lr_scheduler", numbered)


if __name__ == "__main__":
    unittest.main()
