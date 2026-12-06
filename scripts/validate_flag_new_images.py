"""
Validate scripts/flag_new_images.py on the annotated out-of-fold images,
pretending they are NOT in mor_dig.

For each CV fold k:
- the images of fold k are predicted by the fold-k model only (the model
  that never saw them; the coordinates are checked against the existing
  out-of-fold val_errors.csv), with peak confidence and, for flip-trained
  models, the mirrored pass. Check D needs several models per image and is
  therefore not available, as in the current pipeline on OOF predictions.
- the reference tables are rebuilt WITHOUT the images of fold k (neither
  their mor_dig row nor their annotation is used), so no image is compared
  with itself. Only the genus (from mor_dig species) and the annotated scale
  are passed as metadata, as a user would for a new image.
- body length comes from the mask ("mask" variant) or from the foreground
  box only ("bbox" variant, as for images without a mask).

The flags are compared with the current pipeline (scripts/flag_outliers.py,
rerun here on the same val_errors.csv in a temporary folder, so the
comparison uses the current code): agreement, flag_level crosstab, and how
many known failures (true WL error > --fail-pct) are caught.

    python scripts/validate_flag_new_images.py --oof cv_heatmap_oof --runs cv_heatmap_s1

Output: outputs/analysis/<out_name>/comparison.csv and summary.md.
"""

import argparse
import contextlib
import io
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import flag_outliers  # noqa: E402
from scripts.flag_new_images import (  # noqa: E402
    BODY_FILE,
    FLAGS,
    annotated_table,
    build_data_references,
    flag_table,
    genus_of,
    image_key,
    load_references,
    predict_images,
    prediction_table,
    resolve_device,
    run_dirs_of,
    trained_with_flip,
)
from scripts.predict_oof import fold_config  # noqa: E402

LEVELS = ["scale_error", "high", "review", "ok"]


def current_pipeline(oof_dir, args):
    """flag_outliers.py on a copy of val_errors.csv; returns its outliers.csv."""
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "oof"
        model_dir.mkdir()
        shutil.copy(oof_dir / "val_errors.csv", model_dir / "val_errors.csv")
        fo_args = flag_outliers.parse_args(
            [
                "--model",
                "oof",
                "--analysis-root",
                tmp,
                "--max-examples",
                "0",
                "--mor-dig",
                args.mor_dig,
                "--annotations",
                args.annotations,
                "--images-dir",
                args.images_dir,
            ]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            flag_outliers.main(fo_args)
        return pd.read_csv(model_dir / "outliers.csv")


def fold_runs(run_dirs):
    """fold index -> run dir, read from each run's config."""
    out = {}
    for run_dir in run_dirs:
        cfg = OmegaConf.load(run_dir / "config.yaml")
        out[fold_config(cfg.datasets.val)[1]] = run_dir
    return out


def body_variant(body, source):
    """body table of one variant: image, body_px, body_source."""
    px = body[f"body_{source}_px"]
    return pd.DataFrame(
        {
            "image": body["image"],
            "body_px": px,
            "body_source": np.where(px.notna(), source, "none"),
        }
    )


def new_flags(oof, mor_dig, annotated, body, model_refs, args):
    """flag_table per fold, references without the fold; both body variants."""
    device = resolve_device(args.device)
    runs = fold_runs(run_dirs_of(args.runs))
    flip = trained_with_flip(list(runs.values()))
    genus = dict(zip(mor_dig["image"].map(image_key), mor_dig["species"].map(genus_of)))
    out = {"mask": [], "bbox": []}
    max_diff = 0.0
    for fold, part in oof.groupby("fold"):
        names = part["image"].tolist()
        preds = predict_images(
            [ROOT / args.images_dir / n for n in names],
            [runs[fold]],
            device,
            args.batch_size,
            flip=flip,
            log_every=0,
        )
        pred = prediction_table(names, preds)
        coords = ["pred_x1", "pred_y1", "pred_x2", "pred_y2"]
        diff = np.abs(pred[coords].to_numpy() - part[coords].to_numpy()).max()
        max_diff = max(max_diff, float(diff))

        refs = build_data_references(mor_dig, annotated, body, exclude=names)
        meta = pd.DataFrame(
            {
                "image": names,
                "genus": [genus.get(image_key(n)) for n in names],
                "px_per_mm": part["px_per_mm"].to_numpy(),
            }
        )
        for source in out:
            df = flag_table(
                pred, meta, body_variant(body, source), refs, model_refs, args
            )
            out[source].append(df.assign(fold=fold))
        print(f"  fold {fold}: {len(names)} images", flush=True)
    print(f"max |pred - OOF pred| = {max_diff:.3f} px (same model, same images)")
    if max_diff > 1.0:
        raise RuntimeError("predictions differ from the out-of-fold file")
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}, flip


def md_table(df, index=True, floatfmt=".1f"):
    """Markdown table without the optional tabulate dependency."""
    if index:
        df = df.reset_index()

    def cell(v):
        return format(v, floatfmt) if isinstance(v, float) else str(v)

    header = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += [
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join(lines)


def crosstab(a, b, name_a, name_b):
    t = pd.crosstab(pd.Categorical(a, LEVELS), pd.Categorical(b, LEVELS), dropna=False)
    t.index = [f"{name_a}: {v}" for v in t.index]
    t.index.name = f"{name_a} \\ {name_b}"
    t.columns = list(t.columns)
    return t


def kappa(a, b):
    """Cohen's kappa of two boolean vectors."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def summary(cmp, new, args, flip):
    lines = [
        f"# flag_new_images validation: {args.oof} ({args.runs})",
        "",
        f"{len(cmp)} annotated out-of-fold images, each predicted by the fold "
        "model that did not see it; references rebuilt without the fold. "
        f"Flip consistency: {'on' if flip else 'off (models not trained with flips)'}. "
        "Check D: not available (one model per image). "
        f"OOF WL MAE {cmp['abs_wl_err_mm'].mean():.4f} mm, MAPE "
        f"{cmp['ape_pct'].mean():.2f}%.",
        "",
        "'Flagged' means flag_level high or review; scale_error is counted "
        "separately. A position outlier counts as check C only when another "
        "check fires.",
        "",
        "## Checks of the new pipeline (mask body length)",
        "",
    ]
    df = new["mask"]
    rows = []
    for key, col in FLAGS.items():
        lev_col = f"check_{key}_level"
        rows.append(
            {
                "check": key,
                "flagged (mask)": int(df[col].sum()),
                "flagged (bbox)": int(new["bbox"][col].sum()),
                "reference level (mask)": str(df[lev_col].value_counts().to_dict()),
            }
        )
    lines += [md_table(pd.DataFrame(rows), index=False), ""]
    lines += [
        f"E split: low confidence {int(df['flag_E_confidence'].sum())}, "
        f"flip inconsistency {int(df['flag_E_flip'].sum())}. "
        f"Position outliers not counted (C alone): {int(df['c_alone'].sum())} (mask), "
        f"{int(new['bbox']['c_alone'].sum())} (bbox). "
        f"Body source of the bbox variant: {new['bbox']['body_source'].value_counts().to_dict()}.",
        "",
    ]

    for variant in ("mask", "bbox"):
        cur, nw = cmp["current_flagged"], cmp[f"new_{variant}_flagged"]
        lines += [
            f"## Agreement with the current pipeline ({variant} body length)",
            "",
            f"flagged: both {int((cur & nw).sum())}, current only "
            f"{int((cur & ~nw).sum())}, new only {int((~cur & nw).sum())}, neither "
            f"{int((~cur & ~nw).sum())}; agreement {(cur == nw).mean():.1%}, "
            f"Cohen's kappa {kappa(cur, nw):.2f}.",
            "",
            md_table(
                crosstab(
                    cmp["current_level"], cmp[f"new_{variant}_level"], "current", "new"
                )
            ),
            "",
        ]

    fail = cmp["ape_pct"] > args.fail_pct
    lines += [
        f"## Known failures (true WL error > {args.fail_pct:g}%) and flagged images",
        "",
        "| set | n | flagged by current | flagged by new (mask) | flagged by new (bbox) |",
        "|---|---|---|---|---|",
    ]
    sets = [
        (f"error > {args.fail_pct:g}%", fail),
        ("error > 20%", cmp["ape_pct"] > 20),
        ("flagged by current", cmp["current_flagged"]),
        ("error < 5% (false alarms)", cmp["ape_pct"] < 5),
    ]
    for name, sel in sets:
        lines.append(
            f"| {name} | {int(sel.sum())} | {int(cmp.loc[sel, 'current_flagged'].sum())} | "
            f"{int(cmp.loc[sel, 'new_mask_flagged'].sum())} | "
            f"{int(cmp.loc[sel, 'new_bbox_flagged'].sum())} |"
        )
    lines.append(
        "| scale_error (separate) | | "
        + " | ".join(
            str(int((cmp[c] == "scale_error").sum()))
            for c in ("current_level", "new_mask_level", "new_bbox_level")
        )
        + " |"
    )
    show = cmp[
        fail
        | (cmp["current_level"] != "ok")
        | (cmp["new_mask_level"] != "ok")
        | (cmp["new_bbox_level"] != "ok")
    ]
    cols = [
        "image",
        "genus",
        "ape_pct",
        "current_level",
        "current_checks",
        "new_mask_level",
        "new_mask_checks",
        "new_bbox_level",
        "new_bbox_checks",
    ]
    lines += [
        "",
        "## Images flagged by either pipeline or with a known failure",
        "",
        md_table(show.sort_values("ape_pct", ascending=False)[cols], index=False),
        "",
    ]
    return "\n".join(lines)


def main(args):
    oof_dir = ROOT / "outputs" / "analysis" / args.oof
    oof = pd.read_csv(oof_dir / "val_errors.csv")
    mor_dig = pd.read_csv(ROOT / args.mor_dig)
    annotated = annotated_table(
        ROOT / args.annotations, ROOT / args.images_dir, mor_dig
    )
    body = pd.read_csv(ROOT / args.ref_dir / BODY_FILE)
    _, model_refs = load_references(args.ref_dir, args.runs)
    if model_refs is None:
        raise FileNotFoundError(
            f"no model reference for {args.runs}: run "
            f"`flag_new_images.py build-references --runs {args.runs}`"
        )
    print(f"{args.oof}: {len(oof)} images | current pipeline ...", flush=True)
    current = current_pipeline(oof_dir, args)
    print("new pipeline, per fold:", flush=True)
    new, flip = new_flags(oof, mor_dig, annotated, body, model_refs, args)

    cmp = oof[["image", "fold", "abs_wl_err_mm", "ape_pct"]].merge(
        current[["image", "genus", "flag_level", "checks_fired", "flag_any"]].rename(
            columns={
                "flag_level": "current_level",
                "checks_fired": "current_checks",
                "flag_any": "current_flag_any",
            }
        ),
        on="image",
    )
    for variant, df in new.items():
        cmp = cmp.merge(
            df[["image", "flag_level", "checks_fired", "flag_any"]].rename(
                columns={
                    "flag_level": f"new_{variant}_level",
                    "checks_fired": f"new_{variant}_checks",
                    "flag_any": f"new_{variant}_flag_any",
                }
            ),
            on="image",
        )
    for prefix in ("current", "new_mask", "new_bbox"):
        cmp[f"{prefix}_flagged"] = cmp[f"{prefix}_level"].isin(["high", "review"])
    if len(cmp) != len(oof):
        raise RuntimeError("images lost while merging")

    out_dir = ROOT / "outputs" / "analysis" / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmp.to_csv(out_dir / "comparison.csv", index=False)
    for variant, df in new.items():
        df.to_csv(out_dir / f"flags_{variant}.csv", index=False)
    text = summary(cmp, new, args, flip)
    (out_dir / "summary.md").write_text(text)
    print(text)
    print(f"Saved {(out_dir / 'summary.md').relative_to(ROOT)}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--oof", default="cv_heatmap_oof", help="outputs/analysis/<oof>/val_errors.csv"
    )
    parser.add_argument("--runs", default="cv_heatmap_s1")
    parser.add_argument(
        "--out-name", default=None, help="default flag_new_validation_<oof>"
    )
    parser.add_argument("--fail-pct", type=float, default=10.0)
    parser.add_argument("--ref-dir", default="outputs/analysis/flag_references")
    parser.add_argument("--mor-dig", default="data/mor_dig.csv")
    parser.add_argument("--annotations", default="data/WL_digitalized.csv")
    parser.add_argument("--images-dir", default="data/images/original")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--z-threshold", type=float, default=3.5)
    parser.add_argument("--min-genus-size", type=int, default=5)
    parser.add_argument("--mad-floor", type=float, default=0.02)
    parser.add_argument("--min-batch", type=int, default=20)
    parser.add_argument("--scale-ratio-high", type=float, default=5.0)
    parser.add_argument("--scale-ratio-low", type=float, default=0.3)
    args = parser.parse_args(argv)
    args.out_name = args.out_name or f"flag_new_validation_{args.oof}"
    return args


if __name__ == "__main__":
    main(parse_args())
