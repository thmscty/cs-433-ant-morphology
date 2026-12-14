import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from scripts import plot_flags as pf
from scripts.flag_new_images import (
    FLAGS,
    body_lengths,
    build_data_references,
    build_model_references,
    check_heatmap,
    check_wl_body,
    check_wl_range,
    combine_new,
    flag_table,
    flip_distance,
    foreground_mask,
    group_stats,
    image_key,
    list_images,
    load_references,
    lookup,
    model_pool,
    principal_extent,
    read_meta,
    read_name_list,
    review_decisions,
    root_path,
    strip_ext,
    unflip,
    z_from_stats,
)

ARGS = types.SimpleNamespace(
    z_threshold=3.5,
    min_genus_size=5,
    mad_floor=0.02,
    scale_ratio_high=5.0,
    scale_ratio_low=0.3,
)


def refs_frame(rows):
    return pd.DataFrame(rows).assign(genus=lambda d: d["genus"].fillna(""))


def stats(quantity, level, genus, n, median, mad):
    return dict(
        quantity=quantity, level=level, genus=genus, n=n, median=median, mad=mad
    )


class BodyLengthTests(unittest.TestCase):
    def test_principal_extent_of_rotated_bar(self):
        mask = np.zeros((200, 200), bool)
        for t in np.linspace(0, 100, 400):  # 45 degree bar, length 100 * sqrt(2)
            mask[int(50 + t), int(50 + t)] = True
        self.assertAlmostEqual(principal_extent(mask), 99 * np.sqrt(2), delta=2)

    def test_principal_extent_empty_is_nan(self):
        self.assertTrue(np.isnan(principal_extent(np.zeros((5, 5), bool))))

    def test_foreground_is_largest_dark_blob(self):
        rgb = np.full((100, 160, 3), 200, np.uint8)
        rgb[40:60, 20:140] = 40  # ant: 120 px long
        rgb[5:8, 5:8] = 40  # speck, not the largest blob
        fg = foreground_mask(rgb)
        self.assertFalse(fg[6, 6])
        self.assertAlmostEqual(principal_extent(fg), 119, delta=2)

    def test_mask_must_be_single_channel_at_photo_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            Image.new("RGB", (200, 100)).save(folder / "a.jpg")
            for mode, size in [("L", (100, 200)), ("RGB", (200, 100))]:
                Image.new(mode, size).save(folder / "a.png")
                with self.assertRaisesRegex(ValueError, "a.png"):
                    body_lengths(["a.jpg"], folder, folder)

    def test_mask_first_then_bbox_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "img").mkdir()
            (tmp / "mask").mkdir()
            rgb = np.full((100, 200, 3), 210, np.uint8)
            rgb[40:60, 30:170] = 30
            for name in ("a.jpg", "b.jpg"):
                Image.fromarray(rgb).save(tmp / "img" / name)
            mask = np.zeros((100, 200), np.uint8)
            mask[45:55, 50:150] = 2  # label > 0 is the ant
            Image.fromarray(mask).save(tmp / "mask" / "a.png")
            out = body_lengths(["a.jpg", "b.jpg"], tmp / "img", tmp / "mask")
            self.assertEqual(out["body_source"].tolist(), ["mask", "bbox"])
            self.assertAlmostEqual(out["body_px"][0], 99, delta=1)
            self.assertAlmostEqual(out["body_px"][1], 139, delta=6)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.mor_dig = pd.DataFrame(
            {
                "image": [f"img{i}" for i in range(8)],
                "species": ["Aa x"] * 6 + ["Bb y"] * 2,
                "TL": 5.0,
                "WL": [1.0, 1.1, 0.9, 1.0, 1.2, 50.0, 2.0, 2.2],
            }
        )

    def test_group_stats_global_and_genus(self):
        rows = pd.DataFrame(group_stats("q", [1, 2, 3, np.nan], ["A", "A", "B", "B"]))
        glob = rows[rows["level"] == "global"].iloc[0]
        self.assertEqual(glob["n"], 3)
        self.assertEqual(glob["median"], 2)
        a = rows[(rows["level"] == "genus") & (rows["genus"] == "A")].iloc[0]
        self.assertEqual((a["n"], a["median"], a["mad"]), (2, 1.5, 0.5))

    def test_exclude_removes_images_from_every_reference(self):
        annotated = pd.DataFrame(
            {
                "image": ["img0.jpg", "img1.jpg"],
                "genus": ["Aa", "Aa"],
                "true_wl_px": [100.0, 120.0],
            }
        )
        body = pd.DataFrame(
            {
                "image": ["img0.jpg", "img1.jpg"],
                "body_mask_px": [400.0, 400.0],
                "body_bbox_px": [500.0, np.nan],
            }
        )
        refs = build_data_references(
            self.mor_dig, annotated, body, exclude=["img5.jpg", "img1"]
        )
        wl = refs[(refs["quantity"] == "log_wl_mm") & (refs["genus"] == "Aa")].iloc[0]
        self.assertEqual(wl["n"], 4)  # img1 and img5 left out
        ratio = refs[(refs["quantity"] == "wl_body_mask") & (refs["level"] == "global")]
        self.assertEqual(ratio["n"].iloc[0], 1)
        self.assertAlmostEqual(ratio["median"].iloc[0], 0.25)

    def test_lookup_falls_back_genus_global_none(self):
        refs = refs_frame(
            [
                stats("q", "global", None, 50, 1.0, 0.1),
                stats("q", "genus", "Big", 10, 2.0, 0.2),
                stats("q", "genus", "Small", 3, 9.0, 0.2),
            ]
        )
        self.assertEqual(lookup(refs, "q", "Big", 5)[2], "genus")
        self.assertEqual(lookup(refs, "q", "Small", 5)[:3], (1.0, 0.1, "global"))
        self.assertEqual(lookup(refs, "q", None, 5)[2], "global")
        self.assertEqual(lookup(refs, "q", "Big", 100)[2], "none")
        self.assertEqual(lookup(None, "q", "Big", 5)[2], "none")

    def test_z_from_stats_uses_mad_floor(self):
        self.assertAlmostEqual(z_from_stats(1.1, 1.0, 0.0, 0.02), 0.6745 * 0.1 / 0.02)
        self.assertTrue(np.isnan(z_from_stats(1.1, 1.0, 0.0, 0.0)))


class FlipTests(unittest.TestCase):
    def test_unflip_maps_mirrored_prediction_back(self):
        # true points (0.2, 0.3) and (0.6, 0.4); on the mirrored image the
        # left point is the mirrored right one
        mirrored = np.array([[0.4, 0.4, 0.8, 0.3]])
        back = unflip(mirrored)
        np.testing.assert_allclose(back, [[0.6, 0.4, 0.2, 0.3]])
        d = flip_distance(np.array([[[0.2, 0.3, 0.6, 0.4]]]), back[None])
        np.testing.assert_allclose(d, [[0.0]], atol=1e-12)

    def test_model_references(self):
        points = np.zeros((2, 3, 4))
        points[:, :, 2] = 10
        points[1, :, 0] = 2  # second fold 2 px off on the first point
        preds = {
            "points": points,
            "confidence": np.full((2, 3), 0.04),
            "flip_points": points.copy(),
        }
        refs = build_model_references(preds, np.array([[30.0, 40.0]] * 3))
        q = refs.set_index("quantity")
        self.assertEqual(
            set(q.index),
            {
                "fold_spread_rel@ens",
                "confidence@ens",
                "confidence@1",
                "flip_rel@ens",
                "flip_rel@1",
            },
        )
        self.assertAlmostEqual(q.loc["fold_spread_rel@ens", "median"], 0.5 / 50)
        self.assertEqual(q.loc["confidence@1", "n"], 6)


class CheckTests(unittest.TestCase):
    def frame(self, **cols):
        base = dict(
            image=["a"],
            genus=["Aa"],
            width=[1000.0],
            height=[800.0],
            pred_x1=[300.0],
            pred_y1=[400.0],
            pred_x2=[600.0],
            pred_y2=[400.0],
            pred_wl_px=[300.0],
            px_per_mm=[300.0],
            n_models=[5],
        )
        base.update(cols)
        return pd.DataFrame(base)

    def test_wl_range_scale_error_candidate(self):
        refs = refs_frame(
            [
                stats("log_wl_mm", "genus", "Aa", 10, np.log(0.1), 0.1),
                stats("log_wl_mm", "global", None, 100, 0.0, 0.5),
            ]
        )
        df = check_wl_range(self.frame(), refs, 3.5, 5, 5.0, 0.3)
        self.assertEqual(df["check_A_level"][0], "genus")
        self.assertAlmostEqual(df["wl_ratio_ref"][0], 10.0)
        self.assertTrue(df["flag_A_wl_range"][0] and df["off_scale"][0])

    def test_scale_error_candidate_needs_genus_reference(self):
        # the global WL range is too wide: off by 10x against the global
        # median is no evidence of a wrong scale
        refs = refs_frame(
            [
                stats("log_wl_mm", "genus", "Aa", 3, np.log(0.1), 0.1),
                stats("log_wl_mm", "global", None, 100, np.log(0.1), 0.1),
            ]
        )
        for genus in (None, "Aa"):  # unknown genus; genus below min_count
            df = check_wl_range(self.frame(genus=[genus]), refs, 3.5, 5, 5.0, 0.3)
            self.assertEqual(df["check_A_level"][0], "global")
            self.assertAlmostEqual(df["wl_ratio_ref"][0], 10.0)
            self.assertTrue(df["flag_A_wl_range"][0])
            self.assertFalse(df["off_scale"][0])

    def test_wl_range_without_scale_is_not_scored(self):
        refs = refs_frame([stats("log_wl_mm", "global", None, 100, 0.0, 0.5)])
        df = check_wl_range(self.frame(px_per_mm=[np.nan]), refs, 3.5, 5, 5.0, 0.3)
        self.assertEqual(df["check_A_status"][0], "no_scale")
        self.assertEqual(df["check_A_level"][0], "none")
        self.assertFalse(df["flag_A_wl_range"][0] or df["off_scale"][0])

    def test_wl_body_uses_reference_of_its_source(self):
        refs = refs_frame(
            [
                stats("wl_body_mask", "global", None, 50, 0.3, 0.01),
                stats("wl_body_bbox", "global", None, 50, 0.6, 0.01),
            ]
        )
        df = self.frame(
            image=["a", "b"],
            genus=["Aa", None],
            pred_wl_px=[300.0, 300.0],
            body_px=[1000.0, 500.0],
            body_source=["mask", "bbox"],
            **{
                k: v * 2
                for k, v in dict(
                    width=[1000.0],
                    height=[800.0],
                    pred_x1=[300.0],
                    pred_y1=[400.0],
                    pred_x2=[600.0],
                    pred_y2=[400.0],
                    px_per_mm=[300.0],
                    n_models=[5],
                ).items()
            },
        )
        df = check_wl_body(df, refs, 3.5, 5, 0.02)
        np.testing.assert_allclose(df["z_wl_body"], [0.0, 0.0])
        self.assertEqual(df["check_B_level"].tolist(), ["global", "global"])

    def test_frozen_reference_is_run_specific_and_batch_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            refs = refs_frame([stats("confidence@1", "global", None, 64, 0.14, 0.006)])
            refs.to_csv(folder / "references.csv", index=False)
            refs.to_csv(folder / "model_selected.csv", index=False)
            with self.assertRaisesRegex(FileNotFoundError, "model_other.csv"):
                load_references(folder, "other")
            _, frozen = load_references(folder, "selected")
            for n in (1, 30):
                df = pd.DataFrame(
                    {"confidence": [0.04] * n, "flip_rel": 0.01, "n_models": 1}
                )
                out = check_heatmap(df, frozen, 3.5, 5, 0.02)
                self.assertTrue(out.check_E_level.eq("model").all())
                self.assertTrue(out.flag_E_heatmap.all())
                self.assertTrue(out.z_flip.isna().all())
                self.assertTrue(out.check_E_flip_level.eq("none").all())

    def test_scale_diagnosis_requires_all_applicable_pixel_scores(self):
        df = pd.DataFrame({c: False for c in FLAGS.values()}, index=range(5))
        df["off_scale"] = df["flag_A_wl_range"] = True
        df["px_per_mm"] = df["pred_wl_mm"] = df["pred_wl_px"] = 1.0
        df["n_models"] = [1, 1, 1, 2, 1]
        df["z_wl"] = 6.0
        df["z_wl_body"] = [np.nan, 0, 0, 0, 0]
        df["z_confidence"] = [0, np.inf, 0, 0, 0]
        df["z_flip"] = [0, 0, np.nan, 0, 0]
        df["z_fold_spread"] = np.nan
        out = review_decisions(combine_new(df))
        self.assertEqual(out.flag_level.tolist(), ["review"] * 4 + ["scale_error"])
        self.assertEqual(out.qc_unavailable.tolist(), [True] * 4 + [False])
        self.assertTrue(out.needs_review.all())
        self.assertEqual(combine_new(df, heatmap=False).flag_level[1], "scale_error")
        self.assertEqual(combine_new(df, flip=False).flag_level[2], "scale_error")

    def test_heatmap_check_never_uses_incoming_batch_as_reference(self):
        rng = np.random.default_rng(0)
        conf = 0.04 + rng.normal(0, 0.001, 30)
        conf[0] = 0.01  # far too low
        df = pd.DataFrame({"confidence": conf, "flip_rel": np.nan, "n_models": 5})
        df = check_heatmap(df, None, 3.5, 5, 0.02)
        self.assertTrue(df.z_confidence.isna().all())
        self.assertTrue(df.check_E_level.eq("none").all())
        self.assertEqual(df["check_E_flip_level"][0], "not_available")
        self.assertFalse(df.flag_E_heatmap.any())

    def test_missing_peak_does_not_disable_an_available_flip_check(self):
        df = pd.DataFrame({"confidence": [np.nan], "flip_rel": [0.5], "n_models": [1]})
        refs = refs_frame([stats("flip_rel@1", "global", None, 64, 0.01, 0.001)])
        result = check_heatmap(df, refs, 3.5, 5, 0.02)
        self.assertTrue(result.z_confidence.isna().all())
        self.assertTrue(result.flag_E_flip.all())

    def test_heatmap_check_off_for_regression_models(self):
        df = pd.DataFrame({"confidence": [np.nan], "flip_rel": [0.5], "n_models": [5]})
        df = check_heatmap(df, None, 3.5, 5, 0.02, heatmap=False)
        self.assertEqual(df["check_E_level"][0], "not_available")
        self.assertFalse(df["flag_E_heatmap"][0])

    def test_flag_levels(self):
        df = pd.DataFrame({c: False for c in FLAGS.values()}, index=range(4))
        df["off_scale"] = [True, True, False, False]
        df.loc[0, "flag_A_wl_range"] = True  # off scale, pixel checks clean
        df.loc[1, ["flag_A_wl_range", "flag_E_heatmap"]] = True  # pixels wrong too
        df.loc[2, "flag_B_wl_body"] = True
        df = combine_new(
            df.assign(
                n_models=1,
                z_wl_body=0.0,
                z_fold_spread=np.nan,
                z_confidence=0.0,
                z_flip=0.0,
            )
        )
        self.assertEqual(
            df["flag_level"].tolist(), ["scale_error", "high", "review", "ok"]
        )
        self.assertEqual(df["checks_fired"].tolist(), ["A", "AE", "B", "-"])

    def test_wl_body_outlier_blocks_scale_error(self):
        # B is pixel-only (WL px / body px): a wrong scale cannot make it
        # fire, so off scale + B means the landmarks themselves are wrong
        df = pd.DataFrame({c: False for c in FLAGS.values()}, index=range(1))
        df["off_scale"] = [True]
        df.loc[0, ["flag_A_wl_range", "flag_B_wl_body"]] = True
        df = combine_new(
            df.assign(
                n_models=1,
                z_wl_body=0.0,
                z_fold_spread=np.nan,
                z_confidence=0.0,
                z_flip=0.0,
            )
        )
        self.assertEqual(df["flag_level"].tolist(), ["high"])


class InputTests(unittest.TestCase):
    def test_image_key(self):
        self.assertEqual(image_key("x_p_1.JPG"), "x_p_1")
        self.assertEqual(image_key("x_p_1.png"), "x_p_1")
        self.assertEqual(image_key("x_p_1"), "x_p_1")

    def test_read_meta_species_and_optional_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "meta.csv"
            pd.DataFrame(
                {
                    "image": ["a", "b.jpg"],
                    "species": ["Aa x", "Bb y"],
                    "px_per_mm": [100.0, -1.0],
                }
            ).to_csv(path, index=False)
            meta = read_meta(path, ["a.jpg", "b.jpg", "c.jpg"])
        self.assertEqual(meta["genus"].tolist(), ["Aa", "Bb", None])
        self.assertEqual(meta["px_per_mm"][0], 100.0)
        self.assertTrue(meta["px_per_mm"][1:].isna().all())

    def test_read_meta_normalizes_genus(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "meta.csv"
            pd.DataFrame(
                {"image": ["a", "b", "c"], "genus": [" camponotus ", "PHEIDOLE", None]}
            ).to_csv(path, index=False)
            meta = read_meta(path, ["a.jpg", "b.jpg", "c.jpg"])
            self.assertEqual(meta["genus"].tolist(), ["Camponotus", "Pheidole", None])
            pd.DataFrame({"image": ["a", "b"], "species": [" aa x", None]}).to_csv(
                path, index=False
            )
            meta = read_meta(path, ["a.jpg", "b.jpg"])
        self.assertEqual(meta["genus"].tolist(), ["Aa", None])

    def test_read_name_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "names.txt"
            path.write_text("image,species\na_p_1.jpg,Aa x\nb_p_1,Bb y\n")
            self.assertEqual(read_name_list(path), ["a_p_1.jpg", "b_p_1"])

    def test_root_path(self):
        from scripts.flag_new_images import ROOT

        self.assertEqual(root_path("data/x.csv"), ROOT / "data" / "x.csv")
        self.assertEqual(root_path("/abs/x.csv"), Path("/abs/x.csv"))
        self.assertIsNone(root_path(None))

    def test_model_pool_skips_annotated_excluded_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for n in ("a", "b", "c", "d"):
                (tmp / f"{n}.jpg").write_bytes(b"")
            mor_dig = pd.DataFrame({"image": ["a", "b", "c", "d", "e"]})
            annotated = pd.DataFrame({"image": ["a.jpg"]})
            pool = model_pool(mor_dig, annotated, tmp, exclude=["c.jpg"])
        self.assertEqual(pool, ["b.jpg", "d.jpg"])

    def test_read_meta_without_csv(self):
        meta = read_meta(None, ["a.jpg"])
        self.assertIsNone(meta["genus"][0])
        self.assertTrue(np.isnan(meta["px_per_mm"][0]))

    def test_list_images_with_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for n in ("a.jpg", "b.png", "notes.txt"):
                (tmp / n).write_bytes(b"")
            self.assertEqual(list_images(tmp)[0], ["a.jpg", "b.png"])
            pd.DataFrame({"image": ["b", "zz"]}).to_csv(tmp / "m.csv", index=False)
            self.assertEqual(list_images(tmp, tmp / "m.csv"), (["b.png"], ["zz"]))


class FlagTableTests(unittest.TestCase):
    def test_end_to_end_records_levels(self):
        rows = [stats("log_wl_mm", "global", None, 100, 0.0, 0.3)]
        for name, med in [
            ("wl_body_mask", 0.3),
            ("wl_body_bbox", 0.25),
        ]:
            rows.append(stats(name, "global", None, 100, med, 0.05))
        refs = refs_frame(rows)
        model_refs = refs_frame(
            [
                stats("fold_spread_rel@ens", "global", None, 500, 0.003, 0.001),
                stats("confidence@ens", "global", None, 500, 0.037, 0.001),
            ]
        )
        pred = pd.DataFrame(
            dict(
                image=["a"],
                width=[1000.0],
                height=[800.0],
                pred_x1=[300.0],
                pred_y1=[400.0],
                pred_x2=[600.0],
                pred_y2=[400.0],
                pred_wl_px=[300.0],
                n_models=[5],
                fold_spread_px=[2.0],
                fold_spread_rel=[0.0016],
                confidence=[0.037],
                flip_px=[np.nan],
                flip_rel=[np.nan],
            )
        )
        meta = pd.DataFrame({"image": ["a"], "genus": [None], "px_per_mm": [300.0]})
        body = pd.DataFrame(
            {"image": ["a"], "body_px": [1000.0], "body_source": ["mask"]}
        )
        df = flag_table(pred, meta, body, refs, model_refs, ARGS)
        row = df.iloc[0]
        self.assertEqual(row["flag_level"], "ok")
        self.assertEqual(
            [row[f"check_{k}_level"] for k in "ABDE"],
            ["global", "global", "model", "model"],
        )


class HelperTests(unittest.TestCase):
    def test_strip_ext(self):
        self.assertEqual(strip_ext("casent0001_p_1.jpg"), "casent0001_p_1")
        self.assertEqual(strip_ext("casent0001_p_1.JPEG"), "casent0001_p_1")
        self.assertEqual(strip_ext("casent0001_p_1"), "casent0001_p_1")
        self.assertEqual(strip_ext("a.jpg.png"), "a.jpg.png")


def notebook_check(
    name, quantity, value, table, genus, min_n, floor, log, saved_z, fired
):
    """check() as defined in notebook 09 before it moved to plot_flags.check_row."""
    from scripts import flag_new_images as fn

    med, mad, level, n = fn.lookup(table, quantity, genus, min_n)
    z = fn.z_from_stats(np.log(value) if log else value, med, mad, floor)
    assert saved_z is None or np.isclose(z, saved_z, equal_nan=True), name
    return pd.DataFrame(
        {
            "value": value,
            "reference": f"{level} (n = {n})",
            "median": np.exp(med) if log else med,
            "MAD": mad,
            "z": z,
            "fired": "yes" if fired else "no",
        },
        index=[name],
    )


def notebook_genus_table(refs):
    """The genus table of notebook 09 before it moved to plot_flags."""
    wide = refs[refs["level"] == "genus"].pivot(
        index="genus", columns="quantity", values=["n", "median", "mad"]
    )
    return pd.DataFrame(
        {
            "n (mor_dig)": wide[("n", "log_wl_mm")].astype("Int64"),
            "median WL (mm)": np.exp(wide[("median", "log_wl_mm")].astype(float)),
            "MAD (log WL)": wide[("mad", "log_wl_mm")].astype(float),
            "n (annotated)": wide[("n", "wl_body_mask")].astype("Int64"),
            "median WL / body": wide[("median", "wl_body_mask")].astype(float),
        }
    )


class PlotFlagsTableTests(unittest.TestCase):
    """plot_flags.check_row / genus_reference_table match the notebook 09 code."""

    def setUp(self):
        rng = np.random.default_rng(0)
        big = ["Big"] * 30 + ["Small"] * 3 + ["Other"] * 12
        log_wl = rng.normal(0.0, 0.3, len(big))
        ratio = rng.normal(0.4, 0.04, len(big))
        self.refs = pd.DataFrame(
            group_stats("log_wl_mm", log_wl, big)
            + group_stats("wl_body_mask", ratio, big)
        )

    def test_check_row_matches_notebook(self):
        cases = [
            # A: log scale, no MAD floor, genus reference
            ("A WL (mm)", "log_wl_mm", 0.78, "Big", 0.0, True, True),
            # B: genus too small -> global reference, default floor
            ("B WL / body", "wl_body_mask", 0.41, "Small", 0.02, False, False),
            # unknown genus -> global
            ("B WL / body (no genus)", "wl_body_mask", 0.55, None, 0.02, False, True),
        ]
        for name, quantity, value, genus, floor, log, fired in cases:
            want = notebook_check(
                name, quantity, value, self.refs, genus, 5, floor, log, None, fired
            )
            got = pf.check_row(
                name,
                quantity,
                value,
                self.refs,
                genus,
                min_n=5,
                floor=floor,
                log=log,
                saved_z=want["z"].iloc[0],
                fired=fired,
            )
            pd.testing.assert_frame_equal(got, want)
        self.assertEqual(
            pf.check_row(
                "B", "wl_body_mask", 0.41, self.refs, "Small", min_n=5, floor=0.02
            )["reference"].iloc[0],
            "global (n = 45)",
        )

    def test_check_row_asserts_saved_z(self):
        with self.assertRaises(AssertionError):
            pf.check_row(
                "A", "log_wl_mm", 0.78, self.refs, "Big", min_n=5, floor=0.0, saved_z=99
            )

    def test_genus_reference_table_matches_notebook(self):
        got = pf.genus_reference_table(self.refs)
        pd.testing.assert_frame_equal(got, notebook_genus_table(self.refs))
        self.assertEqual(sorted(got.index), ["Big", "Other", "Small"])
        self.assertEqual(int(got.loc["Big", "n (mor_dig)"]), 30)


if __name__ == "__main__":
    unittest.main()
