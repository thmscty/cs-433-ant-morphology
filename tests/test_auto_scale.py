import unittest

import numpy as np
import pandas as pd


class AutoScaleTests(unittest.TestCase):
    def predictions(self):
        return pd.DataFrame(
            dict(
                image=["a", "b", "c", "d", "e"],
                pred_x1=[0] * 5,
                pred_y1=[0] * 5,
                pred_x2=[30] * 5,
                pred_y2=[40] * 5,
                pred_wl_mm=[2.0] * 5,
                true_wl_mm=[2.5] * 5,
            )
        )

    def test_join_uses_image_names_and_never_falls_back(self):
        from src.utils.auto_scale import add_auto_scale, auto_scale_metrics

        scales = pd.DataFrame(
            dict(
                image=["c", "a", "b", "d"],
                px_per_mm=[0, 20, 25, np.inf],
                check=["False", "false", "True", "false"],
            )
        )
        result = add_auto_scale(self.predictions(), scales)
        self.assertEqual(
            result.auto_scale_status.tolist(),
            ["accepted", "flagged", "invalid", "invalid", "missing"],
        )
        self.assertEqual(result.pred_wl_mm_auto.iloc[0], 2.5)
        self.assertTrue(result.pred_wl_mm_auto.iloc[1:].isna().all())
        self.assertTrue((result.pred_wl_mm == 2).all())
        self.assertTrue((result.true_wl_mm == 2.5).all())
        stats = auto_scale_metrics(result)
        self.assertEqual(stats["auto_scale_coverage"], 0.2)
        self.assertEqual(stats["auto_WL_MAE_mm"], 0)
        self.assertEqual(stats["manual_scale_WL_MAE_mm_paired"], 0.5)

    def test_missing_table_keeps_all_rows_without_fake_scores(self):
        from src.utils.auto_scale import add_auto_scale, auto_scale_metrics

        result = add_auto_scale(self.predictions(), None)
        self.assertEqual(len(result), 5)
        self.assertTrue(result.pred_wl_mm_auto.isna().all())
        self.assertEqual(auto_scale_metrics(result)["auto_scale_coverage"], 0)
        self.assertTrue(np.isnan(auto_scale_metrics(result)["auto_WL_MAE_mm"]))

    def test_duplicate_images_and_unknown_flags_are_not_accepted(self):
        from src.utils.auto_scale import add_auto_scale

        scales = pd.DataFrame(
            dict(image=["a", "a"], px_per_mm=[20, 20], check=[False, False])
        )
        with self.assertRaises(ValueError):
            add_auto_scale(self.predictions(), scales)
        scales = scales.iloc[:1].copy()
        scales["check"] = "unknown"
        result = add_auto_scale(self.predictions(), scales)
        self.assertTrue(result.pred_wl_mm_auto.isna().all())


class ScaleInferenceTests(unittest.TestCase):
    def test_inference_exports_auto_results_and_reports_coverage(self):
        import tempfile
        from pathlib import Path

        import torch
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate

        from src.model.landmark_net import LandmarkNet
        from src.trainer.inferencer import Inferencer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scales = root / "scales.csv"
            pd.DataFrame(
                {"image": ["a"], "px_per_mm": [10.0], "check": [False]}
            ).to_csv(scales, index=False)
            with initialize_config_dir(
                config_dir=str(Path("src/configs").resolve()), version_base=None
            ):
                config = compose(config_name="inference_ant")
            config.inferencer.auto_scale_path = str(scales)
            batch = dict(
                image=torch.zeros(2, 3, 64, 64),
                landmarks=torch.tensor([[0.2, 0.3, 0.7, 0.4]] * 2),
                orig_size=torch.tensor([[100.0, 100.0]] * 2),
                px_per_mm=torch.tensor([20.0, 20.0]),
                wl_mm=torch.tensor([2.0, 2.0]),
                image_name=["a", "b"],
            )
            runner = Inferencer(
                model=LandmarkNet(backbone="resnet18", pretrained=False),
                config=config,
                device="cpu",
                dataloaders={"val": [batch]},
                save_path=root,
                metrics=instantiate(config.metrics),
                batch_transforms={"inference": None},
                skip_model_load=True,
            )
            logs = runner.run_inference()["val"]
            result = pd.read_csv(root / "val/predictions.csv")
            self.assertEqual(logs["auto_scale_coverage"], 0.5)
            self.assertAlmostEqual(
                result.pred_wl_mm_auto.iloc[0], 2 * result.pred_wl_mm.iloc[0], places=5
            )
            self.assertTrue(np.isnan(result.pred_wl_mm_auto.iloc[1]))
            self.assertEqual(result.auto_scale_status.tolist(), ["accepted", "missing"])


class ScaleCacheTests(unittest.TestCase):
    def test_unfinished_ocr_cache_is_unavailable_instead_of_blocking_predictions(self):
        import tempfile
        from pathlib import Path

        from src.utils.auto_scale import add_auto_scale, load_scale_table

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scale_auto.csv"
            pd.DataFrame(
                {"image": ["a"], "len_px": [100], "legend_raw": ["1 mm"]}
            ).to_csv(path, index=False)
            with self.assertWarnsRegex(UserWarning, "unfinished"):
                scales = load_scale_table(path)
            self.assertIsNone(scales)
            result = add_auto_scale(AutoScaleTests().predictions(), scales)
            self.assertTrue((result.auto_scale_status == "unavailable").all())
