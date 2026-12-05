import unittest

import numpy as np
import pandas as pd

from scripts.evaluate_test import bootstrap_ci, markdown_table, paired, summarize


def table(images, err):
    err = np.asarray(err, dtype=float)
    return pd.DataFrame(
        {
            "image": images,
            "abs_wl_err_mm": err,
            "ape_pct": err * 10,
            "landmark_err_px": err * 100,
        }
    )


class TestEvaluateTest(unittest.TestCase):
    def test_bootstrap_ci_brackets_the_mean_and_is_deterministic(self):
        diff = np.random.default_rng(1).normal(-0.02, 0.01, size=74)
        low, high = bootstrap_ci(diff, n_boot=2000, seed=0)
        self.assertLess(low, diff.mean())
        self.assertGreater(high, diff.mean())
        self.assertEqual((low, high), bootstrap_ci(diff, n_boot=2000, seed=0))

    def test_constant_difference_gives_a_zero_width_ci(self):
        low, high = bootstrap_ci(np.full(10, -0.5), n_boot=500)
        self.assertAlmostEqual(low, -0.5)
        self.assertAlmostEqual(high, -0.5)

    def test_paired_matches_images_not_row_order(self):
        a = table(["x", "y", "z"], [0.3, 0.1, 0.2])
        b = table(["z", "x", "y"], [0.1, 0.1, 0.2])  # diffs: x -0.2, y +0.1, z -0.1
        out = paired(a, b, n_boot=500)
        row = out.loc["WL_MAE_mm"]
        self.assertAlmostEqual(row["mean_diff_b_minus_a"], -0.2 / 3)
        self.assertEqual((row["n_b_better"], row["n_a_better"]), (2, 1))
        self.assertAlmostEqual(out.loc["WL_MAPE", "mean_diff_b_minus_a"], -2 / 3)

    def test_paired_rejects_different_image_sets(self):
        with self.assertRaises(ValueError):
            paired(table(["x", "y"], [1, 2]), table(["x", "w"], [1, 2]), n_boot=10)

    def test_summarize_means(self):
        out = summarize({"r": table(["x", "y"], [0.1, 0.3])})
        self.assertAlmostEqual(out.loc["r", "WL_MAE_mm"], 0.2)
        self.assertAlmostEqual(out.loc["r", "landmark_err_px"], 20.0)
        self.assertEqual(out.loc["r", "n"], 2)

    def test_markdown_table(self):
        df = pd.DataFrame({"n": [74.0], "WL_MAE_mm": [0.03612]}, index=["r"])
        self.assertEqual(
            markdown_table(df, "run"),
            "| run | n | WL_MAE_mm |\n|---|---|---|\n| r | 74 | 0.0361 |",
        )


if __name__ == "__main__":
    unittest.main()
