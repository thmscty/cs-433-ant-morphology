import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from omegaconf import OmegaConf

from scripts.results import tuning


class HeatmapGridTests(unittest.TestCase):
    def setUp(self):
        rows = {
            tuning.REFERENCE if point == (0.0003, 2, 0.0001) else str(point): point
            for point in sorted(tuning.GRID)
        }
        self.table = pd.DataFrame.from_dict(
            rows, orient="index", columns=tuning.PARAMETERS
        ).rename_axis("Run")
        self.table["MAE (mm)"] = 0.04
        self.table.loc[tuning.REFERENCE, "MAE (mm)"] = 0.03
        self.table.iloc[0, -1] = 0.02

    def test_grid_requires_all_eighteen_unique_points(self):
        self.assertEqual(len(self.table), 18)
        tuning.validate_grid(self.table)
        with self.assertRaises(ValueError):
            tuning.validate_grid(self.table.iloc[1:])
        self.table.iloc[1] = self.table.iloc[0]
        with self.assertRaises(ValueError):
            tuning.validate_grid(self.table)

    def test_only_validation_and_training_splits_allowed(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = {"datasets": {"train": {}, "val": {}, "test": {}}}
            OmegaConf.save(OmegaConf.create(cfg), folder / "config.yaml")
            with self.assertRaisesRegex(ValueError, "training and validation only"):
                tuning.trial_config(folder)

    def test_sensitivity_reranks_after_each_omission(self):
        errors = pd.DataFrame({tuning.REFERENCE: [1, 1, 1], "trial": [0, 0, 4]})
        checks = tuning.sensitivity(errors)
        self.assertEqual(checks.at["trial", "First after omitting one photo"], 1)
        self.assertEqual(
            checks.at[tuning.REFERENCE, "First after omitting one photo"], 2
        )
        self.assertEqual(checks.at[tuning.REFERENCE, "Δ MAE low"], 0)
        self.assertEqual(checks.at[tuning.REFERENCE, "Δ MAE high"], 0)

    def test_ranks_by_mae_and_compares_with_the_actual_reference(self):
        with TemporaryDirectory() as tmp, patch.object(
            tuning, "OUTPUT", Path(tmp) / "grid.csv"
        ):
            self.table.to_csv(tuning.OUTPUT)
            scores = tuning.load_grid(0.03)
            self.assertAlmostEqual(scores.iloc[0]["Δ MAE (mm)"], -0.01)
            self.assertAlmostEqual(scores.iloc[-1]["Δ MAE (mm)"], 0.01)
            with self.assertRaises(AssertionError):
                tuning.load_grid(0.04)
