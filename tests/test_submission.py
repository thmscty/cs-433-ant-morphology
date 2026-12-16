"""Regression checks for the expanded split, YOLO export and single-model review."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

from scripts import extract_scale
from scripts import flag_new_images as qc
from scripts.evaluate_test import test_dataset as checkpoint_dataset
from scripts.finalize_scale import training_rows, verify_export
from scripts.results import analysis, plots, review
from src.datasets.ant_landmarks import split_indices
from src.utils import scale_yolo as y


class ExpandedSplitTests(unittest.TestCase):
    # Sorted filenames from the archived validation and test exports, plus
    # their complement in the 804 annotations. No lab images needed here.
    expected = {
        "train": (
            563,
            "f43648bab7c42dd55ca64acfdd7e333149c2fafdb170547ef8fd1fcb772c57f7",
        ),
        "val": (
            121,
            "94315086bb874ed76b8496f59a0915f069550363dcddec3ad9211d3d7781e9e5",
        ),
        "test": (
            120,
            "d0330c4ed4cf7cd2c6a14b97202d4ff17a5a40bd6883a603dc6bed8091447f41",
        ),
    }

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.images = self.root / "data/images/original"
        self.images.mkdir(parents=True)
        self.labels = pd.read_csv(analysis.ANNOTATIONS)
        photo = Image.new("L", (4, 4))
        for name in self.labels.image:
            photo.save(self.images / name)
        self.options = dict(
            annotations_path=str(analysis.ANNOTATIONS),
            images_dir=str(self.images),
            split=[0.7, 0.15, 0.15],
            split_seed=42,
            min_wl_px=50,
        )

    def checkpoint_test(self):
        cfg = OmegaConf.create(
            {
                "datasets": {"val": self.options},
                "img_size": 384,
                "transforms": {"instance_transforms": {"inference": None}},
            }
        )
        return checkpoint_dataset(cfg)

    def test_archived_membership_including_checkpoint_evaluation(self):
        for part, expected in self.expected.items():
            ds = (
                self.checkpoint_test()
                if part == "test"
                else analysis.AntLandmarkDataset(part, **self.options)
            )
            names = sorted(row["image_name"] for row in ds._index)
            digest = hashlib.sha256("\n".join(names).encode()).hexdigest()
            self.assertEqual((len(names), digest), expected)

    def test_final_training_config_uses_effective_test_defaults(self):
        with initialize_config_dir(
            version_base=None, config_dir=str(analysis.ROOT_PATH / "src/configs")
        ):
            cfg = compose(config_name="final_train")
        self.assertNotIn("test", cfg.datasets)
        cfg.datasets.val.annotations_path = self.options["annotations_path"]
        with patch("src.datasets.ant_landmarks.ROOT_PATH", self.root):
            ds = checkpoint_dataset(cfg)
        names = sorted(row["image_name"] for row in ds._index)
        digest = hashlib.sha256("\n".join(names).encode()).hexdigest()
        self.assertEqual((len(names), digest), self.expected["test"])

    def test_missing_training_photo_stops_every_split_before_permutation(self):
        missing = training_rows(self.labels).image.iloc[0]
        (self.images / missing).unlink()
        with patch("src.datasets.ant_landmarks.split_indices") as split:
            for part in ("train", "val"):
                with self.assertRaisesRegex(FileNotFoundError, missing):
                    analysis.AntLandmarkDataset(part, **self.options)
            with self.assertRaisesRegex(FileNotFoundError, missing):
                self.checkpoint_test()
            split.assert_not_called()

    def test_reordered_duplicate_or_unusable_annotations_cannot_shift_splits(self):
        path = self.images / analysis.ANNOTATIONS.name
        self.options["annotations_path"] = str(path)
        for labels in (
            self.labels.iloc[::-1],
            self.labels.iloc[1:],
            self.labels.assign(image=self.labels.image.iloc[0]),
            self.labels.assign(scale=0),
        ):
            labels.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "expanded"):
                self.checkpoint_test()


class CalibrationTests(unittest.TestCase):
    def test_replay_catalogue_and_exclude_validation_legends(self):
        labels = pd.read_csv(analysis.ANNOTATIONS)
        table = pd.read_csv(analysis.DATA / "scale_auto.csv")
        catalogue = pd.read_csv(analysis.DATA / "mor_dig.csv")
        replay = verify_export(table, labels, catalogue).set_index("image")
        self.assertEqual((len(replay), (~replay.check).sum()), (3542, 3505))
        self.assertFalse(replay.loc[replay.check, "px_per_mm"].notna().any())
        order, bounds = split_indices(len(labels))
        for split, (n, accepted) in zip(
            ["train", "val", "test"], [(563, 560), (121, 120), (120, 117)]
        ):
            names = labels.iloc[order[slice(*bounds[split])]].image
            self.assertEqual(
                (len(names), (~replay.loc[names].check).sum()), (n, accepted)
            )
        allowed, _ = y.legend_rules(training_rows(labels))
        self.assertNotIn(3.0, allowed["antweb"])
        self.assertTrue(replay.at["antweb1041430_p_1.jpg", "check"])
        table.loc[0, "px_per_mm"] += 1
        with self.assertRaises(AssertionError):
            verify_export(table, labels, catalogue)
        with self.assertRaises(ValueError):
            verify_export(table.iloc[1:], labels, catalogue)

    def test_units_unknown_source_and_failed_readings(self):
        raw = pd.DataFrame(
            {
                "image": ["ant1", "ant2", "ant3", "123.jpg", "ant4", "ant5"],
                "len_px": [100, 100, np.nan, 50, 0, 100],
                "legend_raw": ["500 µm", ").2 mm", "1 mm", "0:2 mm", "1 mm", "0.2 mm"],
            }
        )
        out = y.finalize(raw, {"ant": {0.5, 1}}, {0.2, 0.5, 1})
        np.testing.assert_allclose(
            out.px_per_mm, [200, np.nan, np.nan, 250, np.nan, np.nan]
        )
        self.assertEqual(out.check.tolist(), [False, True, True, False, True, True])
        with self.assertRaises(ValueError):
            y.finalize(pd.concat([raw, raw]), {}, {1})

    def test_geometric_refinement_handles_both_polarities(self):
        for background in (0, 255):
            image = Image.new("L", (300, 200), background)
            ImageDraw.Draw(image).rectangle((70, 154, 209, 156), fill=255 - background)
            bar = y.refine_bar(image, (60, 144, 220, 166))
            self.assertAlmostEqual(bar["len_px"], 140, delta=1)
            self.assertEqual(bar["x2"] - bar["x1"], bar["len_px"])

    @patch("scripts.extract_scale.version", return_value="test")
    @patch("scripts.extract_scale.y.extract")
    def test_resume_is_specific_to_weights_and_reapplies_vocabulary(
        self, extract, version
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights, photo = root / "best.pt", root / "ant.jpg"
            weights.write_bytes(b"first")
            photo.touch()
            extract.return_value = {
                "image": photo.name,
                "len_px": 120,
                "legend_raw": "1 mm",
            }
            train = pd.DataFrame({"image": ["ant1.jpg"], "scale": [1.0]})

            def run():
                return extract_scale.export([photo], weights, None, None, train, root)

            self.assertEqual(run().px_per_mm.iloc[0], 120)
            train["scale"] = 0.5
            self.assertTrue(run().check.iloc[0])
            self.assertEqual(extract.call_count, 1)
            weights.write_bytes(b"second")
            run()
            self.assertEqual(extract.call_count, 2)


class ReviewTests(unittest.TestCase):
    def test_union_missing_overlap_and_unavailable(self):
        data = pd.DataFrame(
            dict(
                cohort="Test",
                flag_level=["ok", "review", "high", "ok", "ok"],
                px_per_mm=[np.nan, np.nan, 1, 1, 1],
                pred_wl_px=2.0,
                pred_wl_mm=[np.nan, np.nan, 2.0, 2.0, 2.0],
                z_wl=[np.nan, np.nan, 4.0, 0.0, 0.0],
                z_wl_body=[0.0, 0.0, 0.0, np.nan, 0.0],
                z_confidence=0.0,
                z_flip=0.0,
                n_models=1,
            )
        )
        result = qc.review_decisions(data)
        self.assertEqual(result.needs_review.tolist(), [True, True, True, True, False])
        counts = review.workload(result).loc["Test"]
        self.assertEqual(counts.tolist(), [5, 2, 2, 1, 1, 4, 1, 20])
        self.assertEqual(result.accepted_wl_mm.count(), 1)
        data.loc[4, "pred_wl_mm"] = np.inf
        self.assertTrue(qc.review_decisions(data).needs_review.all())

    def test_flag_command_requires_named_reference_and_routes_missing_mask(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(qc, "ROOT", Path(tmp)):
            root = Path(tmp)
            Image.new("RGB", (100, 80)).save(root / "a.jpg")
            pd.DataFrame({"image": ["a"], "px_per_mm": [30]}).to_csv(
                root / "meta.csv", index=False
            )
            refs = qc.group_stats("log_wl_mm", np.linspace(-1, 1, 10))
            refs += qc.group_stats("wl_body_mask", np.linspace(0.2, 0.4, 10))
            pd.DataFrame(refs).to_csv(root / "references.csv", index=False)
            points = np.array([[[20, 30, 50, 30]]])
            preds = dict(
                sizes=np.array([[100, 80]]),
                points=points,
                flip_points=points,
                confidence=np.array([[0.14]]),
            )
            args = qc.parse_args(
                [
                    "flag",
                    "--images-dir",
                    ".",
                    "--masks-dir",
                    ".",
                    "--csv",
                    "meta.csv",
                    "--ref-dir",
                    ".",
                    "--runs",
                    "selected",
                    "--device",
                    "cpu",
                ]
            )
            with patch.object(qc, "run_dirs_of", return_value=[root]), patch.object(
                qc, "trained_with_flip", return_value=True
            ), patch.object(qc, "predict_images", return_value=preds):
                with self.assertRaisesRegex(FileNotFoundError, "model_selected.csv"):
                    qc.cmd_flag(args)
                model = qc.group_stats("confidence@1", np.linspace(0.1, 0.18, 64))
                model += qc.group_stats("flip_rel@1", np.linspace(0, 0.01, 64))
                pd.DataFrame(model).to_csv(root / "model_selected.csv", index=False)
                qc.cmd_flag(args)
                row = pd.read_csv(
                    root / "outputs/analysis/new_images_flags/flags.csv"
                ).iloc[0]
                self.assertEqual(row.check_C_level, "model")
                self.assertEqual(row.check_C_flip_level, "model")
                self.assertTrue(row.qc_unavailable and row.needs_review)
                self.assertFalse(row.flag_any)

    def test_rejected_or_infinite_metadata_cannot_give_a_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "meta.csv"
            pd.DataFrame(
                {
                    "image": ["a", "b", "c"],
                    "check": [True, False, False],
                    "px_per_mm": [100, np.inf, 30],
                }
            ).to_csv(path, index=False)
            meta = qc.read_meta(path, ["c.jpg", "b.jpg", "a.jpg"])
            np.testing.assert_allclose(meta.px_per_mm, [30, np.nan, np.nan])

    def test_plot_reason_uses_current_checks(self):
        row = pd.Series(
            dict(
                flag_A_wl_range=False,
                flag_level="review",
                flag_B_wl_body=False,
                flag_C_confidence=False,
                flag_C_flip=True,
                z_flip=4.0,
                missing_scale=True,
                qc_unavailable=False,
            )
        )
        self.assertIn("flip shift", plots.trigger(row))
        self.assertIn("no accepted scale", plots.trigger(row))

    def test_samples_get_equal_weight(self):
        from types import SimpleNamespace

        import torch

        from src.metrics.tracker import MetricTracker
        from src.trainer.inferencer import Inferencer

        class BatchMean:
            name = "value"

            def __call__(self, image):
                return image.mean().item()

        runner = SimpleNamespace(
            move_batch_to_device=lambda b: b,
            transform_batch=lambda b: b,
            model=lambda **kw: {},
            _collect_landmark_predictions=lambda b: None,
            metrics={"inference": [BatchMean()]},
        )
        metrics = MetricTracker("value")
        for i, batch in enumerate([torch.zeros(8), torch.ones(1)]):
            Inferencer.process_batch(runner, i, {"image": batch}, metrics, "val")
        self.assertAlmostEqual(metrics.avg("value"), 1 / 9)

    def test_mask_axis_in_plot_and_score_agree(self):
        mask = np.zeros((250, 400), bool)
        mask[10:200, 20:360] = True
        mask[10:80, 20:170] = False
        box = plots.plot_flags.oriented_box(mask)
        self.assertAlmostEqual(
            qc.principal_extent(mask), np.linalg.norm(box[1] - box[0])
        )
