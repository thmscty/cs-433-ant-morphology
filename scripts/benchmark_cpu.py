"""Median CPU inference time per image of saved checkpoints.

Protocol (as reported in notebook 06): one batch of eight preprocessed validation images,
two warm-up passes, then seven timed forward passes with at most four threads. Image
loading and preprocessing are not timed. The result depends on the machine, which is
written next to each timing.

    python scripts/benchmark_cpu.py --runs final804_linear final804_heatmap \
        --out data/saved/final804_cpu_ms.csv
"""

import argparse
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.predict_oof import load_fold_model  # noqa: E402
from src.datasets.ant_landmarks import AntLandmarkDataset, load_image  # noqa: E402

BATCH, WARMUP, REPEATS, THREADS = 8, 2, 7, 4


def machine():
    """CPU model and torch version, written next to each timing."""
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        sysctl = ["sysctl", "-n", "machdep.cpu.brand_string"]
        cpu = (
            subprocess.run(sysctl, capture_output=True, text=True).stdout.strip() or cpu
        )
    elif Path("/proc/cpuinfo").exists():
        names = [
            ln.split(":", 1)[1].strip()
            for ln in Path("/proc/cpuinfo").read_text().splitlines()
            if ln.startswith("model name")
        ]
        cpu = names[0] if names else cpu
    return f"{cpu}, {platform.system()}, torch {torch.__version__}"


@torch.inference_mode()
def time_run(run_dir, paths):
    """Median ms/image of one checkpoint on the given images."""
    cfg = OmegaConf.load(run_dir / "config.yaml")
    model, _ = load_fold_model(run_dir, "cpu")
    normalize = instantiate(cfg.transforms.instance_transforms.inference)["image"]
    inputs = torch.stack([normalize(load_image(p, int(cfg.img_size))) for p in paths])
    times = []
    for i in range(WARMUP + REPEATS):
        start = time.perf_counter()
        model(image=inputs)
        if i >= WARMUP:
            times.append((time.perf_counter() - start) * 1000 / len(paths))
    return statistics.median(times)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True, help="folders under saved/")
    parser.add_argument("--annotations", default="data/WL_digitalized_new.csv")
    parser.add_argument(
        "--out", required=True, help="CSV path, relative to the repository"
    )
    args = parser.parse_args(argv)

    torch.set_num_threads(min(THREADS, torch.get_num_threads()))
    val = AntLandmarkDataset(part="val", annotations_path=args.annotations)
    paths = [r["path"] for r in val._index[:BATCH]]
    rows = [
        {
            "run": run,
            "cpu_ms_per_image": time_run(ROOT / "saved" / run, paths),
            "machine": machine(),
        }
        for run in args.runs
    ]
    table = pd.DataFrame(rows)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.round(3).to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
