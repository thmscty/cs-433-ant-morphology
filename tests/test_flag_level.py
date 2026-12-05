import unittest

import numpy as np
import pandas as pd

from scripts.flag_outliers import add_flag_level, combine_flags, scale_error_table


def rows(ratios, fired):
    """One row per (pred / mor_dig ratio, checks fired) pair; mor_dig WL = 1 mm."""
    df = pd.DataFrame(
        {
            "image": [f"img{i}.jpg" for i in range(len(ratios))],
            "pred_wl_mm": np.asarray(ratios, dtype=float),
            "ref_wl_mm": 1.0,
            "pred_x1": 0.0,
            "pred_y1": 0.0,
            "pred_x2": 300.0,
            "pred_y2": 400.0,  # 500 px
            "px_per_mm": 100.0,
        }
    )
    for key, col in [
        ("A", "flag_A_ref_error"),
        ("B", "flag_B_length_genus"),
        ("C", "flag_C_position"),
        ("D", "flag_D_fold_spread"),
    ]:
        df[col] = [key in f for f in fired]
    return combine_flags(df)


class FlagLevelTests(unittest.TestCase):
    def test_levels(self):
        df = add_flag_level(
            rows(
                [9.0, 0.2, 9.0, 9.0, 1.5, 1.1, 1.0, 1.0],
                ["AB", "A", "AC", "D", "AB", "C", "", "BCD"],
            )
        )
        self.assertEqual(
            df["flag_level"].tolist(),
            [
                "scale_error",
                "scale_error",
                "high",
                "review",
                "high",
                "review",
                "ok",
                "high",
            ],
        )

    def test_scale_error_without_any_check(self):
        # e.g. check A not scored (reference_disagreement): ratio alone decides
        df = add_flag_level(rows([6.0], [""]))
        self.assertEqual(df["flag_level"].tolist(), ["scale_error"])

    def test_bounds_are_exclusive_and_configurable(self):
        df = add_flag_level(rows([5.0, 0.3, 4.0], ["A", "A", "A"]))
        self.assertEqual(df["flag_level"].tolist(), ["review"] * 3)
        df = add_flag_level(rows([4.0], ["A"]), ratio_high=3.0)
        self.assertEqual(df["flag_level"].tolist(), ["scale_error"])

    def test_no_scale_is_never_scale_error(self):
        df = add_flag_level(rows([np.nan], [""]))
        self.assertEqual(df["flag_level"].tolist(), ["ok"])

    def test_scale_error_table(self):
        df = add_flag_level(rows([9.0, 1.0, 0.2], ["AB", "", "A"]))
        scales = pd.DataFrame(
            {"image": ["img0.jpg", "img2.jpg"], "legend_raw": ["1 mr", "500 um"]}
        )
        out = scale_error_table(df, scales)
        self.assertEqual(out["image"].tolist(), ["img0.jpg", "img2.jpg"])
        self.assertEqual(out["legend_raw"].tolist(), ["1 mr", "500 um"])
        # 500 px for 1 mm of mor_dig WL
        np.testing.assert_allclose(out["implied_px_per_mm"], [500.0, 500.0])


if __name__ == "__main__":
    unittest.main()
