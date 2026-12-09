import unittest

import numpy as np
import pandas as pd

from scripts.predict_unlabeled import (
    build_table,
    ensemble,
    left_first,
    unlabeled_images,
)
from scripts.show_landmarks import fold_names, has_truth, title_of


class EnsembleTests(unittest.TestCase):
    def test_median_point_and_spread(self):
        # 3 folds, 1 image; p1 at x = 0, 10, 20 (y = 0); p2 fixed at (100, 0)
        folds = np.array(
            [[[0, 0, 100, 0]], [[10, 0, 100, 0]], [[20, 0, 100, 0]]], dtype=float
        )
        median, spread = ensemble(folds)
        np.testing.assert_allclose(median, [[10, 0, 100, 0]])
        # p1 distances 10, 0, 10; p2 distances 0 -> mean over folds of (d1 + d2) / 2
        np.testing.assert_allclose(spread, [(10 + 0 + 10) / 3 / 2])

    def test_points_are_ordered_before_the_median(self):
        a = np.array([[[0, 0, 100, 0]], [[100, 0, 0, 0]]], dtype=float)
        median, spread = ensemble(a)
        np.testing.assert_allclose(median, [[0, 0, 100, 0]])
        np.testing.assert_allclose(spread, [0.0])

    def test_left_first(self):
        np.testing.assert_allclose(left_first([[5, 1, 2, 3]]), [[2, 3, 5, 1]])

    def test_unlabeled_images_ignores_extensions(self):
        mor_dig = pd.DataFrame({"image": ["a_p_1", "b_p_1", "c_p_1"]})
        annotations = pd.DataFrame({"image": ["a_p_1.jpg", "c_p_1.JPEG"]})
        self.assertEqual(unlabeled_images(mor_dig, annotations), ["b_p_1"])


class BuildTableTests(unittest.TestCase):
    def table(self):
        names = ["ok.jpg", "flagged.jpg", "zero.jpg", "missing.jpg"]
        sizes = np.array([[1000, 500]] * 4, dtype=float)
        points = np.array([[[100, 100, 300, 100]] * 4] * 2, dtype=float)  # 200 px
        scales = pd.DataFrame(
            {
                "image": ["ok.jpg", "flagged.jpg", "zero.jpg"],
                "px_per_mm": [100.0, 100.0, 0.0],
                "check": [False, True, False],
            }
        )
        return build_table(names, sizes, points, scales, ["f0", "f1"])

    def test_only_accepted_scales_give_mm(self):
        df = self.table()
        self.assertEqual(
            df["scale_status"].tolist(),
            ["accepted", "no_scale", "no_scale", "no_scale"],
        )
        self.assertEqual(
            df["auto_scale_status"].tolist(),
            ["accepted", "flagged", "invalid", "missing"],
        )
        self.assertAlmostEqual(df["pred_wl_mm"].iloc[0], 2.0)
        self.assertTrue(df["pred_wl_mm"].iloc[1:].isna().all())

    def test_val_errors_format_with_empty_truth(self):
        df = self.table()
        oof_cols = [
            "image",
            "width",
            "height",
            "aspect",
            "px_per_mm",
            "true_x1",
            "true_y1",
            "true_x2",
            "true_y2",
            "pred_x1",
            "pred_y1",
            "pred_x2",
            "pred_y2",
            "err_p1_px",
            "err_p2_px",
            "true_wl_px",
            "true_wl_mm",
            "pred_wl_mm",
            "wl_err_mm",
            "abs_wl_err_mm",
            "ape_pct",
            "landmark_err_px",
            "err_p1_rel",
            "err_p2_rel",
            "wl_frac_of_width",
        ]
        self.assertEqual(df.columns[: len(oof_cols)].tolist(), oof_cols)
        self.assertTrue(
            df[[c for c in oof_cols if c.startswith("true_")]].isna().all().all()
        )
        self.assertIn("fold1_y2", df)
        self.assertTrue((df["fold_spread_px"] == 0).all())


class ShowLandmarksTests(unittest.TestCase):
    def row(self, **kw):
        base = {
            "stem": "a_p_1",
            "species": "G x",
            "mor_dig_wl_mm": 1.23,
            "true_x1": np.nan,
            "true_y1": np.nan,
            "true_x2": np.nan,
            "true_y2": np.nan,
            "true_wl_mm": np.nan,
            "pred_wl_mm": np.nan,
            "ape_pct": np.nan,
            "fold0_x1": 1.0,
            "fold1_x1": 2.0,
            "fold10_x1": 3.0,
        }
        base.update(kw)
        return pd.Series(base)

    def test_prediction_only_title(self):
        row = self.row()
        self.assertFalse(has_truth(row))
        title = title_of(row)
        self.assertIn("WL mor_dig 1.23 mm", title)
        self.assertIn("pred n/a (no scale)", title)
        self.assertNotIn("true", title)

    def test_title_with_truth(self):
        row = self.row(
            true_x1=1.0,
            true_y1=1.0,
            true_x2=2.0,
            true_y2=2.0,
            true_wl_mm=1.2,
            pred_wl_mm=1.3,
            ape_pct=8.3,
        )
        self.assertTrue(has_truth(row))
        self.assertIn("true 1.20 mm | pred 1.30 mm | err 8.3%", title_of(row))

    def test_fold_names_sorted_numerically(self):
        self.assertEqual(fold_names(self.row()), ["fold0", "fold1", "fold10"])


if __name__ == "__main__":
    unittest.main()
