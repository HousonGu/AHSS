"""Classical and gradient-boosting baselines under the shared weekly protocol."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ahss.panel import Panel, save_week
from ahss.learning import direct_design, robust_target

HISTORY_CAP = 365
CHUNK = 400
G = {}


def weekfile(folder, p, w):
    return folder / (str(p.origins[w]) + ".npz")


def load_candidates(folder, p, w):
    with np.load(folder / "candidates" / (str(p.origins[w]) + ".npz")) as f:
        return dict(f)


def run_seasonal_naive(p, folder, test):
    horizon = np.arange(7)
    for w in test:
        rows = np.flatnonzero(p.eligible[w])
        forecast = p.window(w, rows, "y", horizon - 7)
        if not np.isfinite(forecast).all() or (forecast < 0).any():
            raise ValueError(f"{p.dataset} {p.origins[w]}: invalid previous-week sales")
        save_week(weekfile(folder / "seasonal_naive", p, w), rows=rows,
                  series_id=p.series_id[rows], origin=p.origins[w],
                  target_dates=p.dates[p.pos[w] + horizon], forecast=forecast,
                  picked=np.zeros(len(rows), bool), imported=False, tag="full0", seconds=0.)


def _prepare(y):
    """Interpolate missing days; return None when the window has too little data."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() < 7:
        return None
    if not ok.all():
        idx = np.arange(len(y))
        y = np.interp(idx, idx[ok], y[ok])
    return y


def _fallback(y):
    return y[-7:].astype(float) if len(y) >= 7 else np.full(7, float(y.mean()))


def _ets_fit(y):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = _prepare(y)
    if y is None:
        return np.zeros(7)
    try:
        model = ExponentialSmoothing(y, seasonal="add", seasonal_periods=7,
                                     initialization_method="estimated").fit()
        pred = np.asarray(model.forecast(7), float)
        return np.where(np.isfinite(pred), pred, _fallback(y))
    except Exception:
        return _fallback(y)


def _sarima_fit(y):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = _prepare(y)
    if y is None:
        return np.zeros(7)
    try:
        model = SARIMAX(y, order=(1, 0, 1), seasonal_order=(0, 1, 0, 7)).fit(disp=False)
        pred = np.asarray(model.forecast(7), float)
        return np.where(np.isfinite(pred), pred, _fallback(y))
    except Exception:
        return _fallback(y)


def _task(job):
    w, rows, method, cap = job
    p = G["p"]
    start = max(0, p.pos[w] - cap)
    history = p.window(w, rows, "y", np.arange(start - p.pos[w], 0))
    fit = _ets_fit if method == "ets" else _sarima_fit
    out = np.empty((len(rows), 7))
    for i, series in enumerate(history):
        out[i] = fit(series)
    return w, rows, np.maximum(out, 0)


def run_univariate(p, folder, test, method, workers, cap):
    base = folder / method
    base.mkdir(parents=True, exist_ok=True)
    G["p"] = p
    jobs = [(w, rows[c:c + CHUNK], method, cap)
            for w in test for rows in [np.flatnonzero(p.eligible[w])]
            for c in range(0, len(rows), CHUNK)]
    pieces = {}
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for w, rows, pred in pool.map(_task, jobs):
            pieces.setdefault(w, []).append((rows, pred))
    for w in test:
        rows = np.flatnonzero(p.eligible[w])
        pred = np.empty((len(rows), 7))
        for chunk, values in pieces.pop(w):
            pred[np.searchsorted(rows, chunk)] = values
        save_week(weekfile(base, p, w), rows=rows, series_id=p.series_id[rows],
                  origin=p.origins[w], target_dates=p.dates[p.pos[w] + np.arange(7)],
                  forecast=pred, picked=np.zeros(len(rows), bool), imported=False,
                  tag="full0", seconds=(time.monotonic() - start) / len(test))
    return time.monotonic() - start


def _gbm(method, n_jobs):
    if method == "xgboost":
        import xgboost as xgb
        model = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6,
                                 subsample=0.8, colsample_bytree=0.8, n_jobs=n_jobs,
                                 tree_method="hist", verbosity=0)
    else:
        import lightgbm as lgb
        model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63,
                                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, n_jobs=n_jobs, verbose=-1)
    return model


def run_gbm(p, folder, dev, test, method, n_jobs):
    base = folder / method
    base.mkdir(parents=True, exist_ok=True)
    xs, ys = [], []
    for w in dev:
        d = load_candidates(folder, p, w)
        rows = d["rows"]
        y = p.window(w, rows, "y", np.arange(7))
        scale = np.maximum(d["mean"][:, None], 1)
        target = y - d["b"] if method == "lightgbm_resid" else y
        ratio = (target / scale).reshape(-1)
        xs.append(direct_design(d).astype(np.float32))
        ys.append(robust_target(ratio) if method == "lightgbm_resid"
                  else np.clip(ratio, 0., 5.).astype(np.float32))
    x, y = np.vstack(xs), np.concatenate(ys)
    start = time.monotonic()
    model = _gbm(method, n_jobs)
    model.fit(x, y)
    for w in test:
        d = load_candidates(folder, p, w)
        rows = d["rows"]
        scale = np.maximum(d["mean"], 1)[:, None]
        pred = model.predict(direct_design(d).astype(np.float32)).reshape(-1, 7) * scale
        if method == "lightgbm_resid":
            pred = pred + d["b"]
        save_week(weekfile(base, p, w), rows=rows, series_id=p.series_id[rows],
                  origin=p.origins[w], target_dates=p.dates[p.pos[w] + np.arange(7)],
                  forecast=np.maximum(pred, 0), picked=np.zeros(len(rows), bool),
                  imported=False, tag="full0", seconds=0.)
    return time.monotonic() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["favorita", "m5", "rossmann", "rohlik"])
    parser.add_argument("--panels", type=Path, default=ROOT / "data/clean")
    parser.add_argument("--output", type=Path, default=ROOT / "data/source_runs")
    parser.add_argument("--methods", nargs="+",
                        default=["ets", "sarima", "xgboost", "lightgbm", "lightgbm_resid"])
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--history", type=int, default=HISTORY_CAP)
    args = parser.parse_args()
    folder = args.output / "chronos" / args.dataset
    p = Panel(args.panels / (args.dataset + ".npz"))
    dev = np.flatnonzero(p.split == "dev")
    test = np.flatnonzero(p.split == "test")
    timing = {}
    for method in args.methods:
        start = time.monotonic()
        if method == "seasonal_naive":
            run_seasonal_naive(p, folder, test)
        elif method in ("ets", "sarima"):
            run_univariate(p, folder, test, method, args.workers, args.history)
        elif method in ("xgboost", "lightgbm", "lightgbm_resid"):
            run_gbm(p, folder, dev, test, method, args.workers)
        else:
            raise ValueError("Unknown method: " + method)
        timing[method] = time.monotonic() - start
        print(args.dataset, method, "complete %.1fs" % timing[method], flush=True)
    path = folder / "baselines_timing.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    saved.update(timing)
    path.write_text(json.dumps(saved))


if __name__ == "__main__":
    main()
