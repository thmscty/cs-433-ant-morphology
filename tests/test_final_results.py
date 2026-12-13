import unittest

import numpy as np
import pandas as pd

from scripts.results import analysis, review


class FinalResultsTests(unittest.TestCase):
    def setUp(self):
        self.truth = pd.DataFrame(
            {
                "wl_mm": [1.0, 2.0],
                "px_per_mm": [10, 10],
                "landmarks_px": [[0, 0, 10, 0], [0, 0, 20, 0]],
            },
            index=["a", "b"],
        )
        self.pred = pd.DataFrame(
            [[1, 0, 11, 0, 1.0, 1.0], [0, 0, 18, 0, 1.8, 2.0]],
            index=self.truth.index,
            columns=[*analysis.XY, "pred_wl_mm", "true_wl_mm"],
        )

    def test_pair_by_name_and_distinguish_position_from_length(self):
        scores, residuals = analysis.validation_scores(
            {"linear": self.pred.iloc[::-1]}, self.truth
        )
        np.testing.assert_allclose(residuals.linear, [0, -0.2])
        self.assertAlmostEqual(scores.at["linear", "MAE (mm)"], 0.1)
        self.assertAlmostEqual(scores.at["linear", "Endpoint (px)"], 1.0)

    def test_reject_mismatched_calibration(self):
        self.pred.loc["a", "pred_wl_mm"] = 2
        with self.assertRaises(AssertionError):
            analysis.validation_scores({"linear": self.pred}, self.truth)

    def test_paired_errors_use_absolute_values_and_count_strict_wins(self):
        residuals = pd.DataFrame({"ebnet_full": [-1, 2], "linear": [3, -2]})
        comparison = analysis.ebnet_comparison(residuals, ["linear"])
        self.assertEqual(comparison.iloc[0]["Δ MAE (mm)"], -1)
        self.assertEqual(comparison.iloc[0]["EB-Net wins (of 2)"], 1)

    def test_changes_keep_ties_and_separate_length_from_endpoint_error(self):
        errors = pd.DataFrame({"linear": [-3, 2, 1], "heatmap": [1, -2, 2]})
        scores = pd.DataFrame({"Endpoint (px)": {"linear": 4, "heatmap": 6}})
        row = analysis.model_changes(errors, scores, [("linear", "heatmap")]).iloc[0]
        self.assertEqual((row["Improved"], row["Tied"]), (1, 1))
        self.assertAlmostEqual(row["Δ MAE (mm)"], -1 / 3)
        self.assertEqual(row["Δ endpoint (px)"], 2)

    def test_heatmap_loss_matches_direct_two_dimensional_entropy(self):
        truth = self.truth.iloc[:1].assign(width=10, height=10)
        uniform, exact = analysis.heatmap_loss_limits(truth, side=5, sigma=1)
        # Both clicks are at corners, so their truncated targets have equal entropy.
        y, x = np.indices((5, 5))
        target = np.exp(-(x**2 + y**2) / 2)
        target /= target.sum()
        self.assertAlmostEqual(uniform, np.log(25))
        self.assertAlmostEqual(exact, -(target * np.log(target)).sum())

    def test_scale_audit_separates_bar_and_legend_errors_from_rejections(self):
        labels = pd.DataFrame(
            dict(
                image=["a", "b", "c"],
                original_500=True,
                scale=1,
                X1_scale=0,
                Y1_scale=0,
                X2_scale=60,
                Y2_scale=80,
            )
        )
        scales = pd.DataFrame(
            dict(
                image=["c", "a", "b"],
                source="casent",
                check=[True, False, False],
                len_px=[np.nan, 120, 100],
                scale_mm=[np.nan, 1, 2],
                px_per_mm=[np.nan, 120, 50],
            )
        )
        row = review.scale_audit(labels, scales).loc["Original 500"]
        self.assertEqual(review.scale_coverage(scales).at["casent", "Rejected"], 1)
        self.assertEqual((row["Accepted"], row["Wrong legend"]), (2, 1))
        self.assertEqual(row["Median bar bias (px)"], 10)
        self.assertEqual(row["Above 10%"], 2)

    def test_missing_scale_excludes_only_the_automatic_measurement(self):
        flagged = self.pred.assign(
            pred_wl_px=[10, 18],
            pred_wl_mm=[np.nan, 3.0],
            width=100,
            height=100,
            flag_level=["ok", "review"],
        )
        audit = review.audit_flags(flagged, self.truth)
        self.assertEqual(audit["Evaluable"].tolist(), [2, 1, 2])
        self.assertEqual(audit.at["Automatic-scale WL error >10%", "Caught"], 1)

    def test_pipeline_pairs_the_same_photos_under_both_scales(self):
        flagged = pd.DataFrame(
            {"pred_wl_px": [18, 10], "pred_wl_mm": [3.0, np.nan]}, index=["b", "a"]
        )
        scores = review.pipeline_scores(flagged, self.truth)
        self.assertEqual(scores["Images"].tolist(), [2, 1, 1])
        np.testing.assert_allclose(scores["MAE (mm)"], [0.1, 0.2, 1.0])
        np.testing.assert_allclose(scores["MAPE (%)"], [5, 10, 50])
        self.assertEqual(scores.at["Automatic scale · paired", "Errors >10%"], 1)

    def test_review_counts_use_group_sizes_and_count_each_photo_once(self):
        data = pd.DataFrame(
            {
                "cohort": ["Test", "Test", "Demo", "Demo", "Demo"],
                "flag_level": ["review", "ok", "high", "ok", "scale_error"],
            }
        )
        counts = review.review_counts(data)
        self.assertEqual(counts.at["Test", "Rate"], 0.5)
        self.assertEqual(counts.at["All photos", "Flagged"], 3)
        self.assertEqual(counts.at["All photos", "Rate"], 0.6)


if __name__ == "__main__":
    unittest.main()
