import unittest

import numpy as np
import pandas as pd

from scripts.flag_outliers import (
    add_availability,
    check_fold_spread,
    check_length_vs_genus,
    check_position,
    check_reference_error,
    combine_flags,
)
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


def unlabeled_rows():
    """Two predictions without ground truth, one of them without a scale."""
    return pd.DataFrame(
        {
            "image": ["a.jpg", "b.jpg"],
            "genus": ["G", "G"],
            "width": [1000.0, 1000.0],
            "height": [500.0, 500.0],
            "true_x1": np.nan,
            "true_y1": np.nan,
            "true_x2": np.nan,
            "true_y2": np.nan,
            "true_wl_mm": np.nan,
            "pred_x1": [100.0, 100.0],
            "pred_y1": [200.0, 200.0],
            "pred_x2": [400.0, 400.0],
            "pred_y2": [250.0, 250.0],
            "pred_wl_mm": [2.0, np.nan],
            "ref_wl_mm": [1.0, 1.0],
            "ref_tl_mm": [5.0, 5.0],
            "scale_status": ["accepted", "no_scale"],
        }
    )


class MissingGroundTruthTests(unittest.TestCase):
    def test_availability(self):
        df = add_availability(unlabeled_rows())
        self.assertFalse(df["has_ground_truth"].any())
        self.assertEqual(df["scale_status"].tolist(), ["accepted", "no_scale"])

    def test_scale_status_is_derived_when_absent(self):
        df = add_availability(unlabeled_rows().drop(columns="scale_status"))
        self.assertEqual(df["scale_status"].tolist(), ["accepted", "no_scale"])

    def test_check_a_unguarded_and_no_scale(self):
        df = check_reference_error(add_availability(unlabeled_rows()), 0.2, 0.1)
        self.assertEqual(df["check_A_status"].tolist(), ["scored", "no_scale"])
        self.assertEqual(df["flag_A_ref_error"].tolist(), [True, False])

    def test_check_b_no_scale(self):
        mor_dig = pd.DataFrame(
            {
                "species": ["G x"] * 6,
                "TL": [5.0] * 6,
                "WL": [1.0, 1.0, 1.1, 0.9, 1.0, 1.05],
            }
        )
        df = check_length_vs_genus(
            add_availability(unlabeled_rows()), mor_dig, 3.5, 5, 0.02
        )
        self.assertEqual(df["check_B_status"].tolist(), ["scored", "no_scale"])
        self.assertEqual(df["flag_B_length_genus"].tolist(), [True, False])

    def test_check_c_skips_true_rule_without_ground_truth(self):
        ref = pd.DataFrame(
            {
                "genus": ["G"] * 6,
                "angle_deg": [-30.0, -31, -29, -30, -32, -28],
                "mid_x_rel": [0.25, 0.26, 0.24, 0.25, 0.25, 0.26],
                "mid_y_rel": [0.45, 0.44, 0.46, 0.45, 0.45, 0.44],
            }
        )
        df, mode, _ = check_position(
            add_availability(unlabeled_rows()), ref, 3.5, 5, 0.5, 0.02
        )
        self.assertEqual(mode, "genus")
        self.assertTrue(df["pred_position_outlier"].all())
        self.assertFalse(df["true_position_outlier"].any())
        self.assertTrue(df["flag_C_position"].all())  # also for the no_scale row

    def test_check_d(self):
        df = pd.DataFrame({"fold_spread_px": [10.0, 11, 9, 10, 12, 10, 80]})
        df = check_fold_spread(df, 3.5, 5, 0.02)
        self.assertEqual(df["flag_D_fold_spread"].tolist(), [False] * 6 + [True])
        self.assertTrue((df["check_D_status"] == "scored").all())

    def test_check_d_low_spread_is_not_flagged(self):
        df = pd.DataFrame({"fold_spread_px": [10.0, 11, 9, 10, 12, 10, 0]})
        self.assertFalse(
            check_fold_spread(df, 3.5, 5, 0.02)["flag_D_fold_spread"].any()
        )

    def test_check_d_not_available_without_folds(self):
        df = check_fold_spread(pd.DataFrame({"x": [1.0]}), 3.5, 5, 0.02)
        self.assertEqual(df["check_D_status"].tolist(), ["not_available"])

    def test_combine_counts_checks(self):
        df = pd.DataFrame(
            {
                "flag_A_ref_error": [True, False],
                "flag_B_length_genus": [False, False],
                "flag_C_position": [True, False],
                "flag_D_fold_spread": [True, False],
            }
        )
        df = combine_flags(df)
        self.assertEqual(df["checks_fired"].tolist(), ["ACD", "-"])
        self.assertEqual(df["n_checks"].tolist(), [3, 0])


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
            "checks_fired": "CD",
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
        self.assertIn("flags: CD", title)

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
