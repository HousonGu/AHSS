"""Prepare keyed development and test forecasts for the cross-backbone experiment."""
import argparse
from pathlib import Path
import time

import numpy as np

from run import ROOT, save_prediction, weekfile
from ahss.experiments import ALTERNATE_BACKBONES, PATCH_SPARSE_BACKBONES, PATCH_SPARSE_SEEDS
from ahss.learning import direct_design
from ahss.panel import FACTORS, Panel
from baselines import _gbm
from audit_metrics import parquet_forecast
from recent_baselines import TiRex
from report import validate_forecast

HISTORY = np.arange(-56, 0)
DAYS = np.arange(7)


def tree_design(panel, w, rows):
    history = panel.window(w, rows, "y", HISTORY)
    if not np.isfinite(history).all():
        raise ValueError(f"Missing sales history at {panel.origins[w]}")
    features = dict(rows=rows, mean=history.mean(1), std=history.std(1),
                    zero=(history == 0).mean(1), b=history[:, -7:],
                    f1=panel.window(w, rows, "factor1", DAYS),
                    f2=panel.window(w, rows, "factor2", DAYS))
    if panel.dataset == "favorita":
        features["promo"] = panel.window(w, rows, "promo_count", DAYS)
    if panel.dataset == "rohlik":
        features["peer"] = panel.window(w, rows, "peer_share", DAYS)
    return direct_design(features).astype(np.float32), np.maximum(features["mean"], 1)


def fit_tree(panel, first_dev, max_queries, workers):
    split = (panel.split == "fit") & (panel.origins + np.timedelta64(7, "D") <= first_dev)
    weeks = np.flatnonzero(split)
    rng = np.random.default_rng(42)
    eligible = {}
    for w in weeks:
        rows = np.flatnonzero(panel.eligible[w])
        target = panel.window(w, rows, "y", DAYS)
        rows = rows[np.isfinite(target).all(axis=1)]
        if len(rows) > max_queries:
            rows = np.sort(rng.choice(rows, size=max_queries, replace=False))
        if len(rows):
            eligible[w] = rows
    if not eligible:
        raise ValueError("No complete LightGBM training queries before development")
    size = sum(len(rows) for rows in eligible.values()) * len(DAYS)
    w, rows = next(iter(eligible.items()))
    width = tree_design(panel, w, rows[:1])[0].shape[1]
    x = np.empty((size, width), dtype=np.float32)
    y = np.empty(size, dtype=np.float32)
    start = 0
    for w, rows in eligible.items():
        design, scale = tree_design(panel, w, rows)
        stop = start + len(design)
        x[start:stop] = design
        actual = panel.window(w, rows, "y", DAYS)
        y[start:stop] = np.clip(actual / scale[:, None], 0, 5).ravel()
        start = stop
    print(f"{panel.dataset} LightGBM: {size} fitting days across {len(eligible)} origins", flush=True)
    model = _gbm("lightgbm", workers).set_params(random_state=42)
    model.fit(x, y)
    return model


def read_forecast(path, panel, w, rows):
    with np.load(path, allow_pickle=False) as data:
        forecast = validate_forecast(data, panel, w, rows)
    if (forecast < 0).any():
        raise ValueError(f"Negative sales prediction in {path}")
    return forecast


def prepare(args):
    panel = Panel(args.panels / (args.dataset + ".npz"), quick=args.quick)
    dev = np.flatnonzero(panel.split == "dev")
    test = np.flatnonzero(panel.split == "test")
    if not len(dev) or not len(test):
        raise ValueError("Development and test origins are required")
    output = args.output / args.backbone / panel.dataset
    tree = None
    tirex = None
    weeks = np.r_[dev, test]
    if args.week_range:
        start, stop = args.week_range
        if not 0 <= start < stop <= len(weeks):
            raise ValueError(f"Week range {start}:{stop} outside the {len(weeks)}-week dev+test calendar")
        weeks = weeks[start:stop]
    archive = {}
    if args.backbone in PATCH_SPARSE_BACKBONES:
        directory = (args.patch_sparse_runs / panel.dataset / "models" / args.backbone
                     / str(args.source_seed) / "predictions")
        archive = {w: directory / f"{panel.origins[w]}.parquet" for w in weeks}
        missing = [path for w, path in archive.items()
                   if not weekfile(output, panel, w).is_file() and not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} development/test forecasts. "
                                    f"First missing file: {missing[0]}. See the backbone-only server commands.")
    for w in weeks:
        path = weekfile(output, panel, w)
        rows = np.flatnonzero(panel.eligible[w])
        if path.is_file():
            read_forecast(path, panel, w, rows)
            continue
        started = time.monotonic()
        reference = (weekfile(args.tirex_test_runs / panel.dataset / "tirex2", panel, w)
                     if args.tirex_test_runs and panel.split[w] == "test" else None)
        if w in archive:
            truth = panel.window(w, rows, "y", DAYS)
            prediction = parquet_forecast(archive[w], "forecast", panel, w, rows, truth, weekly=True)
            imported = True
        elif reference and reference.is_file():
            prediction = read_forecast(reference, panel, w, rows)
            imported = True
        else:
            imported = False
            prediction = np.empty((len(rows), len(DAYS)), dtype=np.float64)
            if len(rows) and args.backbone == "lightgbm":
                if tree is None:
                    tree = fit_tree(panel, panel.origins[dev[0]], args.max_fit_queries_per_week, args.workers)
                features, scale = tree_design(panel, w, rows)
                prediction[:] = tree.predict(features).reshape(-1, len(DAYS)) * scale[:, None]
            if len(rows) and args.backbone == "tirex2":
                if tirex is None:
                    import torch

                    tirex = TiRex(args)
                for start in range(0, len(rows), args.batch):
                    part = rows[start:start + args.batch]
                    query = panel.window(w, part, "y", HISTORY).astype(np.float32)
                    if not np.isfinite(query).all():
                        raise ValueError(f"Missing TiRex-2 history at {panel.origins[w]}")
                    with torch.inference_mode():
                        prediction[start:start + len(part)] = tirex.predict(panel, w, part, query, None)
            prediction = np.maximum(prediction, 0)
        save_prediction(path, panel, w, rows, prediction, np.zeros(len(rows), dtype=bool),
                        args.backbone, started, imported)
        print(panel.dataset, args.backbone, panel.split[w], panel.origins[w], len(rows),
              "reused" if imported else "predicted", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=FACTORS)
    parser.add_argument("--backbone", required=True, choices=ALTERNATE_BACKBONES)
    parser.add_argument("--panels", type=Path, default=ROOT / "data/clean")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-fit-queries-per-week", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--tirex-model", default="NX-AI/TiRex-2")
    parser.add_argument("--tirex-test-runs", type=Path, help="directory with DATASET/tirex2/ORIGIN.npz")
    parser.add_argument("--patch-sparse-runs", type=Path,
                        help="archive with DATASET/models/BACKBONE/SEED/predictions/ORIGIN.parquet")
    parser.add_argument("--source-seed", type=int, choices=PATCH_SPARSE_SEEDS)
    parser.add_argument("--quick", action="store_true", help="use only with a separate smoke-test output")
    parser.add_argument("--week-range", type=int, nargs=2, metavar=("START", "END"),
                        help="process only this half-open range of the dev+test week list; "
                             "shards write independent week files and may run concurrently")
    args = parser.parse_args()
    if min(args.workers, args.batch, args.max_fit_queries_per_week) < 1:
        parser.error("worker, batch and fitting sizes must be positive")
    if args.tirex_test_runs and (args.backbone != "tirex2" or args.quick):
        parser.error("--tirex-test-runs requires a full TiRex-2 run")
    if args.backbone in PATCH_SPARSE_BACKBONES:
        if args.patch_sparse_runs is None or args.source_seed is None:
            parser.error("PatchTST/SparseTSF require --patch-sparse-runs and --source-seed")
    elif args.patch_sparse_runs is not None or args.source_seed is not None:
        parser.error("--patch-sparse-runs and --source-seed apply to PatchTST/SparseTSF")
    prepare(args)


if __name__ == "__main__":
    main()
