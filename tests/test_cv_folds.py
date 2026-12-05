import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from scripts.predict_oof import fold_config, fold_dataset
from src.datasets.ant_landmarks import AntLandmarkDataset, cv_fold_ids

ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS = ROOT / "data" / "WL_digitalized.csv"
IMAGES = ROOT / "data" / "images" / "original"
CV_RUNS = [ROOT / "saved" / f"cv_resnet34_s1_f{k}" for k in range(5)]
CV_OOF = ROOT / "outputs" / "analysis" / "cv_resnet34_oof" / "val_errors.csv"


class TestCvFoldIds(unittest.TestCase):
    def test_fold_sizes_differ_by_at_most_one_and_are_deterministic(self):
        values = np.random.default_rng(0).normal(size=423)
        ids = cv_fold_ids(values, 5, seed=42)
        sizes = np.bincount(ids, minlength=5)
        self.assertLessEqual(sizes.max() - sizes.min(), 1)
        self.assertEqual(sizes.sum(), 423)
        np.testing.assert_array_equal(ids, cv_fold_ids(values, 5, seed=42))

    def test_every_block_of_sorted_values_spans_all_folds(self):
        values = np.arange(20)[::-1].astype(float)
        ids = cv_fold_ids(values, 5, seed=3)
        ordered = ids[np.argsort(values, kind="stable")]
        for start in range(0, 20, 5):
            self.assertEqual(sorted(ordered[start : start + 5]), [0, 1, 2, 3, 4])


@unittest.skipUnless(
    ANNOTATIONS.exists() and IMAGES.exists(), "needs data/ annotations and images"
)
class TestCvFoldsMatchResnetRuns(unittest.TestCase):
    """The dataset folds are the ones saved/cv_resnet34_s1_f* were trained on."""

    @classmethod
    def setUpClass(cls):
        common = dict(split=(0.7, 0.15, 0.15), split_seed=42, min_wl_px=50)
        cls.val = [
            AntLandmarkDataset("val", n_folds=5, fold=k, **common) for k in range(5)
        ]
        cls.train = [
            AntLandmarkDataset("train", n_folds=5, fold=k, **common) for k in range(5)
        ]
        cls.fixed = {
            part: AntLandmarkDataset(part, **common)
            for part in ("train", "val", "test")
        }

    @staticmethod
    def names(dataset):
        return {r["image_name"] for r in dataset._index}

    def test_fold_sizes(self):
        self.assertEqual([len(d) for d in self.val], [85, 85, 84, 85, 84])

    def test_folds_partition_train_plus_val_and_exclude_test(self):
        pool = self.names(self.fixed["train"]) | self.names(self.fixed["val"])
        test = self.names(self.fixed["test"])
        union = set()
        for k in range(5):
            val, train = self.names(self.val[k]), self.names(self.train[k])
            self.assertFalse(val & train)
            self.assertEqual(val | train, pool)
            self.assertFalse((val | train) & test)
            self.assertFalse(union & val)
            union |= val
        self.assertEqual(union, pool)

    def test_test_part_unchanged_by_cv(self):
        cv_test = AntLandmarkDataset(
            "test", split=(0.7, 0.15, 0.15), split_seed=42, min_wl_px=50, n_folds=5
        )
        self.assertEqual(self.names(cv_test), self.names(self.fixed["test"]))

    @unittest.skipUnless(
        all((d / "info.log").exists() for d in CV_RUNS), "needs saved/cv_resnet34_s1_f*"
    )
    def test_sizes_match_training_logs(self):
        for k, run in enumerate(CV_RUNS):
            log = (run / "info.log").read_text()
            n_val = int(re.search(r"\[val\] \[cv fold \d/5\]: (\d+) images", log)[1])
            n_train = int(
                re.search(r"\[train\] \[cv fold \d/5\]: (\d+) images", log)[1]
            )
            self.assertEqual((len(self.val[k]), len(self.train[k])), (n_val, n_train))

    @unittest.skipUnless(
        all((d / "config.yaml").exists() for d in CV_RUNS),
        "needs saved/cv_resnet34_s1_f*",
    )
    def test_saved_resnet_configs_rebuild_the_same_folds(self):
        # old runs store cv_folds/cv_fold; predict_oof maps them to n_folds/fold
        for k, run in enumerate(CV_RUNS):
            ds_cfg = OmegaConf.load(run / "config.yaml").datasets.val
            self.assertEqual(fold_config(ds_cfg), (5, k))
            rebuilt = fold_dataset(ds_cfg, img_size=384)
            self.assertEqual(self.names(rebuilt), self.names(self.val[k]))

    @unittest.skipUnless(CV_OOF.exists(), "needs outputs/analysis/cv_resnet34_oof")
    def test_images_match_resnet_oof_predictions(self):
        oof = pd.read_csv(CV_OOF)
        for k in range(5):
            self.assertEqual(
                set(oof.loc[oof["fold"] == k, "image"]), self.names(self.val[k])
            )


if __name__ == "__main__":
    unittest.main()
