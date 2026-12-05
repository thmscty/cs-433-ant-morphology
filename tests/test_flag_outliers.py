import unittest

import numpy as np
import pandas as pd

from scripts.flag_outliers import (
    check_reference_error,
    grouped_robust_z,
    merge_with_mor_dig,
    robust_z,
    segment_features,
    strip_ext,
)


class RobustZTests(unittest.TestCase):
    def test_matches_formula(self):
        ref = [1.0, 2.0, 3.0, 4.0, 100.0]  # median 3, MAD 1
        z = robust_z([3.0, 5.0], ref)
        np.testing.assert_allclose(z, [0.0, 2 * 0.6745])

    def test_mad_zero_without_floor_is_not_scored(self):
        z = robust_z([1.0, 2.0], [1.0, 1.0, 1.0, 1.0, 1.0, 2.0], mad_floor=0)
        self.assertTrue(np.isnan(z).all())

    def test_mad_zero_uses_floor(self):
        # median 1, MAD 0 -> MAD = 0.02 * 1
        z = robust_z([1.0, 1.1], [1.0, 1.0, 1.0, 1.0, 1.0, 2.0], mad_floor=0.02)
        np.testing.assert_allclose(z, [0.0, 0.6745 * 0.1 / 0.02])

    def test_small_mad_is_raised_to_floor(self):
        ref = [10.0, 10.0, 10.01, 10.02, 10.03]  # median 10.01, MAD 0.01
        z = robust_z([10.21], ref, mad_floor=0.02)
        np.testing.assert_allclose(z, [0.6745 * 0.2 / (0.02 * 10.01)])

    def test_large_mad_is_unchanged_by_floor(self):
        ref = [1.0, 2.0, 3.0, 4.0, 100.0]  # MAD 1 > 0.02 * 3
        np.testing.assert_allclose(
            robust_z([5.0], ref, mad_floor=0.02), robust_z([5.0], ref, mad_floor=0)
        )

    def test_mad_zero_and_median_zero_is_not_scored(self):
        z = robust_z([1.0], [0.0] * 6, mad_floor=0.02)
        self.assertTrue(np.isnan(z).all())

    def test_small_genus_is_not_scored(self):
        z = robust_z([1.0], [1.0, 2.0, 3.0, 4.0], min_count=5)
        self.assertTrue(np.isnan(z).all())

    def test_nan_reference_values_do_not_count(self):
        z = robust_z([1.0], [1.0, 2.0, 3.0, 4.0, np.nan], min_count=5)
        self.assertTrue(np.isnan(z).all())

    def test_grouped_uses_own_genus_only(self):
        ref_values = [1, 2, 3, 4, 5, 10, 10, 10]
        ref_groups = ["A"] * 5 + ["B"] * 3
        z = grouped_robust_z([3, 100, 10], ["A", "A", "B"], ref_values, ref_groups)
        self.assertEqual(z[0], 0.0)
        self.assertGreater(z[1], 3.5)
        self.assertTrue(np.isnan(z[2]))  # genus B: 3 rows < 5


class MergeTests(unittest.TestCase):
    def test_strip_ext(self):
        self.assertEqual(strip_ext("casent0001_p_1.jpg"), "casent0001_p_1")
        self.assertEqual(strip_ext("casent0001_p_1.JPEG"), "casent0001_p_1")
        self.assertEqual(strip_ext("casent0001_p_1"), "casent0001_p_1")
        self.assertEqual(strip_ext("a.jpg.png"), "a.jpg.png")

    def test_merge_strips_jpg_and_adds_genus(self):
        errors = pd.DataFrame(
            {
                "image": ["a_p_1.jpg", "b_p_1.jpeg", "missing.jpg"],
                "pred_wl_mm": [1, 2, 3],
            }
        )
        mor_dig = pd.DataFrame(
            {
                "image": ["a_p_1", "b_p_1", "c_p_1"],
                "species": ["Camponotus foo", "Pheidole bar", "Atta baz"],
                "TL": [5.0, 3.0, 4.0],
                "WL": [1.5, 0.9, 1.2],
            }
        )
        merged = merge_with_mor_dig(errors, mor_dig)
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged["image"].tolist(), errors["image"].tolist())
        self.assertEqual(merged["genus"].tolist()[:2], ["Camponotus", "Pheidole"])
        self.assertEqual(merged["ref_wl_mm"].tolist()[:2], [1.5, 0.9])
        self.assertTrue(np.isnan(merged["ref_wl_mm"].iloc[2]))

    def test_merge_rejects_duplicated_reference(self):
        errors = pd.DataFrame({"image": ["a.jpg"]})
        mor_dig = pd.DataFrame(
            {"image": ["a", "a"], "species": ["X y", "X z"], "TL": [1, 1], "WL": [1, 1]}
        )
        with self.assertRaises(ValueError):
            merge_with_mor_dig(errors, mor_dig)


class ReferenceErrorTests(unittest.TestCase):
    def test_reference_disagreement_is_skipped(self):
        df = pd.DataFrame(
            {
                "true_wl_mm": [1.0, 1.0, 1.0, 1.0],
                "ref_wl_mm": [1.0, 1.5, 1.05, np.nan],
                "pred_wl_mm": [1.3, 1.0, 1.0, 1.0],
            }
        )
        out = check_reference_error(df, threshold=0.20, disagreement=0.10)
        self.assertEqual(
            out["check_A_status"].tolist(),
            ["scored", "reference_disagreement", "scored", "not_scored"],
        )
        # row 1 is a 33% "error" vs mor_dig, but mor_dig disagrees with the
        # annotation by 50%, so it is not flagged
        self.assertEqual(out["flag_A_ref_error"].tolist(), [True, False, False, False])

    def test_disagreement_below_threshold_is_scored(self):
        df = pd.DataFrame(
            {"true_wl_mm": [1.0], "ref_wl_mm": [1.1], "pred_wl_mm": [1.5]}
        )
        out = check_reference_error(df, threshold=0.20, disagreement=0.11)
        self.assertEqual(out["check_A_status"].tolist(), ["scored"])
        self.assertTrue(out["flag_A_ref_error"].iloc[0])


class SegmentFeatureTests(unittest.TestCase):
    def test_point_order_does_not_change_features(self):
        a = segment_features([10], [20], [110], [120], [200], [400])
        b = segment_features([110], [120], [10], [20], [200], [400])
        pd.testing.assert_frame_equal(a, b)
        self.assertAlmostEqual(a["angle_deg"][0], 45.0)
        self.assertAlmostEqual(a["mid_x_rel"][0], 0.3)
        self.assertAlmostEqual(a["mid_y_rel"][0], 0.175)


if __name__ == "__main__":
    unittest.main()
