import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from omegaconf import OmegaConf

from scripts.results import tuning
from src.utils.init_utils import saving_init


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

    def test_retrained_trial_replaces_stale_predictions_and_then_skips(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = root / "scripts/queues/heatmap_grid.sh"
            queue.parent.mkdir(parents=True)
            source = (
                tuning.analysis.ROOT_PATH / "scripts/queues/heatmap_grid.sh"
            ).read_text()
            queue.write_text(
                source.split("\nfor lr in")[0] + "\nrun_trial 0.0003 2 0.0001\n"
            )
            run = root / "saved" / tuning.REFERENCE
            run.mkdir(parents=True)
            csv = root / "data/saved" / tuning.REFERENCE / "val/predictions.csv"
            csv.parent.mkdir(parents=True)
            csv.write_text("old")
            (run / "TRAINED").touch()
            stub = root / "stub"
            stub.write_text(
                "#!/bin/bash\necho $1 >> calls\n"
                f'if [[ $1 == train.py ]]; then echo new > "{run}/model_best.pth"\n'
                f'else echo fresh > "{csv}"\nfi\n'
            )
            stub.chmod(0o700)
            for _ in range(2):
                subprocess.run(
                    ["bash", str(queue)],
                    check=True,
                    capture_output=True,
                    env={**os.environ, "PYTHON": str(stub)},
                )
            previous = list((root / "outputs/heatmap_grid").glob("*.previous.*"))
            self.assertEqual([p.read_text() for p in previous], ["old"])
            self.assertEqual(csv.read_text().strip(), "fresh")
            self.assertEqual(
                (root / "calls").read_text().splitlines(), ["train.py", "inference.py"]
            )

    def test_final_queue_requires_weights_even_with_tracked_marker(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = root / "scripts/queues/final804.sh"
            queue.parent.mkdir(parents=True)
            source = (
                tuning.analysis.ROOT_PATH / "scripts/queues/final804.sh"
            ).read_text()
            queue.write_text(source)
            run = root / "saved/final804_heatmap"
            run.mkdir(parents=True)
            (run / "TRAINED").touch()
            stub = root / "stub"
            stub.write_text("#!/bin/bash\necho $1 >> calls\nexit 0\n")
            stub.chmod(0o700)
            result = subprocess.run(
                ["bash", str(queue)],
                capture_output=True,
                env={**os.environ, "PYTHON": str(stub)},
            )
            self.assertEqual((root / "calls").read_text().splitlines(), ["train.py"])
            self.assertNotEqual(result.returncode, 0)

    @patch("src.utils.init_utils.log_git_commit_and_patch")
    def test_metadata_only_run_is_preserved_but_weights_protected(self, log_patch):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / tuning.REFERENCE
            folder.mkdir()
            (folder / "TRAINED").touch()
            (folder / "config.yaml").write_text("old")
            cfg = OmegaConf.create(
                {"trainer": {"override": False}, "writer": {"id_length": 8}}
            )
            saving_init(folder, cfg)
            self.assertEqual(
                (root / ".archive" / folder.name / "config.yaml").read_text(), "old"
            )
            self.assertFalse((folder / "TRAINED").exists())
            (folder / "TRAINED").touch()
            (folder / "model_best.pth").write_bytes(b"weights")
            with self.assertRaises(ValueError):
                saving_init(folder, cfg)
            self.assertEqual((folder / "model_best.pth").read_bytes(), b"weights")

    def test_grid_reader_rejects_interrupted_or_outdated_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "saved" / tuning.REFERENCE
            run.mkdir(parents=True)
            csv = root / "data/saved" / tuning.REFERENCE / "val/predictions.csv"
            csv.parent.mkdir(parents=True)
            csv.write_text("old")
            checkpoint = run / "model_best.pth"
            checkpoint.touch()
            with patch.object(tuning.analysis, "ROOT_PATH", root), patch.object(
                tuning.analysis, "DATA", root / "data"
            ):
                os.utime(csv, (1, 1))
                with self.assertRaisesRegex(ValueError, "Stale"):
                    tuning.analysis.read_export(run.name)
                csv.touch()
                (run / "VALIDATION_PENDING").touch()
                with self.assertRaisesRegex(ValueError, "Stale"):
                    tuning.analysis.read_export(run.name)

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
