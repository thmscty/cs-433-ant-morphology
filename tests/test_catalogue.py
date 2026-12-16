import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import rdata

from scripts.results import catalogue


class CatalogueTests(unittest.TestCase):
    def test_identity_line_and_strict_percentage_boundaries(self):
        x = pd.Series([20.0, 40.0, 60.0, 80.0])
        y = pd.Series([21.0, 36.0, 72.0, 80.0])
        result = catalogue.agreement(x, y)
        self.assertEqual([result[f"<{t}%"] for t in (5, 10, 20)], [25, 50, 75])
        self.assertAlmostEqual(result["Bias (mm)"], 2.25)
        self.assertAlmostEqual(result["MAPE (%)"], 8.75)
        self.assertAlmostEqual(result["R²"], 1 - 161 / 2000)
        with self.assertRaises(AssertionError):
            catalogue.agreement(x, y[::-1])

    def test_without_a_still_requires_scale_positive_length_mask_and_heatmap(self):
        rows = pd.DataFrame(
            dict(
                flag_A_wl_range=[True, False, False, False, False, False, False],
                off_scale=[False, True, False, False, False, False, False],
                flag_B_wl_body=[False, False, False, False, False, True, False],
                flag_C_heatmap=[False, False, False, False, False, False, True],
                n_models=1,
                z_wl=[5.0, 3.0, np.nan, np.nan, 0.0, 0.0, 0.0],
                z_wl_body=[0.0, 0.0, 0.0, 0.0, np.nan, 4.0, 0.0],
                px_per_mm=[10.0, 10.0, np.nan, 10.0, 10.0, 10.0, 10.0],
                pred_wl_mm=[1.0, 1.0, np.nan, 0.0, 1.0, 1.0, 1.0],
                pred_wl_px=[10.0, 10.0, 10.0, 0.0, 10.0, 10.0, 10.0],
                z_confidence=0.0,
                z_flip=0.0,
            )
        )
        original = rows.copy()
        self.assertEqual(
            catalogue.pass_without_a(rows).tolist(),
            [True, True, False, False, False, False, False],
        )
        pd.testing.assert_frame_equal(rows, original)

    def test_archive_rejects_swapped_specimen_ids(self):
        archive = rdata.read_rda(catalogue.ROOT_PATH / "mor_dig.RData")
        ids = list(archive["ant"])
        ids[0], ids[1] = ids[1], ids[0]
        with patch.object(rdata, "read_rda", return_value=dict(archive, ant=ids)):
            with self.assertRaises(AssertionError):
                catalogue.measurements({})

    def test_zero_length_and_overlapping_failures_count_once(self):
        rows = pd.DataFrame(
            dict(
                catalogue_mm=1.0,
                pred_wl_mm=[0.0, np.nan, 1.0],
                pred_wl_px=[0.0, 10.0, 10.0],
                px_per_mm=[10.0, np.nan, 10.0],
                flag_level=["high", "review", "ok"],
                flag_any=[True, True, False],
                valid=[False, False, True],
                matched=[False, False, True],
                z_wl=0.0,
                z_wl_body=0.0,
                z_confidence=0.0,
                z_flip=0.0,
                n_models=1,
            )
        )
        scored = catalogue.qc.review_decisions(rows)
        self.assertTrue(scored.qc_unavailable.iloc[0])
        counts = catalogue.coverage(scored)
        self.assertEqual(counts["Zero WL"], 1)
        self.assertEqual(counts["Invalid after calibration"], 1)
        self.assertEqual(counts["No scale and alarm"], 1)
        self.assertEqual((counts["Review"], counts["Pass"]), (2, 1))
