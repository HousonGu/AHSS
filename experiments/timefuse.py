"""TimeFuse (ICML 2025) fusion adapted to the shared weekly protocol."""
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

CONTEXT = 56
BASES = ["b", "shape"] + [f"full{j}{s}" for j in range(4) for s in ("own", "other")]
AVAIL = ["", ""] + [f"full{j}{s}_x" for j in range(4) for s in ("own", "other")]
ADF_CHUNK = 2000
G = {}


def weekfile(folder, p, w):
    return folder / (str(p.origins[w]) + ".npz")


def _fill(hist):
    """Interpolate missing days so the meta-features see a contiguous window."""
    h = np.asarray(hist, float)
    ok = np.isfinite(h)
    complete = ok.all(1)
    idx = np.arange(h.shape[1])
    filled = h.copy()
    for i in np.flatnonzero(~complete):
        if ok[i].sum() >= 7:
            filled[i] = np.interp(idx, idx[ok[i]], h[i, ok[i]])
    return filled, complete


def _adf_task(args):
    lo, hi = args
    h = G["h"]
    out = np.zeros(hi - lo)
    from statsmodels.tsa.stattools import adfuller
    for k, i in enumerate(range(lo, hi)):
        try:
            try:
                pvalue = adfuller(h[i], autolag="AIC", result_object=False)[1]
            except TypeError:
                pvalue = adfuller(h[i], autolag="AIC")[1]
            out[k] = float(pvalue < .05)
        except Exception:
            out[k] = 0.
    return lo, out


def meta_features(hist, workers):
    """TimeFuse meta-features for a univariate window; the multivariate-only ones are dropped."""
    x, complete = _fill(hist)
    from scipy.stats import skew, kurtosis
    mu = x.mean(1)
    sd = x.std(1)
    a, b = x[:, :-1], x[:, 1:]
    am, bm = a.mean(1), b.mean(1)
    acf1 = ((a - am[:, None]) * (b - bm[:, None])).mean(1) / np.maximum(a.std(1) * b.std(1), 1e-12)
    prev = np.where(a == 0, np.nan, a)
    roc = (b - a) / prev
    roc = np.clip(np.nan_to_num(roc, nan=0., posinf=0., neginf=0.), -10., 10.)
    # Landmarker AutoReg(1): y_t = c + rho y_{t-1} + e.
    rho = (acf1 * a.std(1) * b.std(1)) / np.maximum(a.var(1), 1e-12)
    resid = b - rho[:, None] * a
    psd = np.abs(np.fft.rfft(x - mu[:, None], axis=1)) ** 2
    psd = np.maximum(psd[:, 1:], 0.)
    freqs = np.fft.rfftfreq(x.shape[1])[1:]
    share = psd / np.maximum(psd.sum(1, keepdims=True), 1e-12)
    cols = [mu, sd, x.min(1), x.max(1), skew(x, axis=1), kurtosis(x, axis=1), acf1,
            roc.mean(1), roc.std(1), rho, resid.std(1),
            np.log1p(psd.mean(1)), freqs[np.argmax(psd, 1)],
            -(share * np.log(np.maximum(share, 1e-12))).sum(1),
            skew(psd, axis=1), kurtosis(psd, axis=1)]
    feature = np.nan_to_num(np.column_stack(cols), nan=0., posinf=0., neginf=0.)
    G["h"] = x
    jobs = [(lo, min(lo + ADF_CHUNK, len(x))) for lo in range(0, len(x), ADF_CHUNK)]
    stationarity = np.zeros(len(x))
    if jobs:
        with ProcessPoolExecutor(workers) as pool:
            for lo, values in pool.map(_adf_task, jobs):
                stationarity[lo:lo + len(values)] = values
    G.pop("h", None)
    feature = np.column_stack([feature, stationarity])
    return feature, complete


def load_week(folder, p, w):
    with np.load(folder / "candidates" / (str(p.origins[w]) + ".npz")) as f:
        d = dict(f)
    bases = np.stack([d[name] for name in BASES], 1).astype(np.float32)
    mask = np.ones(bases.shape[:2], bool)
    mask[:, 1] = bases[:, 1].any(1)
    for j, name in enumerate(AVAIL):
        if name:
            mask[:, j] = d[name][:, 0] > 0
    return d, bases, mask


def build(p, folder, weeks, workers, cache):
    xs, bs, ms, ts, ws = [], [], [], [], []
    for w in weeks:
        path = cache / (str(p.origins[w]) + ".npz")
        d, bases, mask = load_week(folder, p, w)
        if path.exists():
            with np.load(path) as f:
                feature, complete = f["feature"], f["complete"].astype(bool)
        else:
            feature, complete = meta_features(p.window(w, d["rows"], "y", np.arange(-CONTEXT, 0)),
                                              workers)
            save_week(path, feature=feature, complete=complete)
        scale = np.maximum(d["mean"], 1.)[:, None]
        xs.append(feature.astype(np.float32))
        # Same bounded ratio scale the gradient-boosting branches use, so a few spikes
        # in a base forecast cannot dominate the fused output.
        bs.append(np.clip(bases / scale[:, None, :], 0., 5.).astype(np.float32))
        ms.append(mask)
        ts.append(np.clip(p.window(w, d["rows"], "y", np.arange(7)) / scale, 0., 5.)
                  .astype(np.float32))
        ws.append(w)
    return [np.concatenate(v) for v in (xs, bs, ms, ts)], ws


def fit_fusor(x, bases, mask, target, device, epochs, batch):
    import torch
    from torch import nn
    torch.manual_seed(0)
    ok = np.isfinite(target) & (mask.sum(1, keepdims=True) > 0)
    x = torch.from_numpy(x).to(device)
    bases = torch.from_numpy(bases).to(device)
    mask = torch.from_numpy(mask).to(device)
    valid = torch.from_numpy(ok).to(device)
    target = torch.from_numpy(np.nan_to_num(target)).to(device)

    class Fusor(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(x.shape[1], bases.shape[1])

        def forward(self, meta, avail):
            weight = torch.softmax(self.fc(meta).masked_fill(~avail, -1e9), dim=-1)
            return weight

    model = Fusor().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.L1Loss(reduction="none")
    mse_fn = nn.MSELoss(reduction="none")
    n = len(x)
    for epoch in range(epochs):
        order = torch.randperm(n, device=device)
        total = 0.
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            weight = model(x[idx], mask[idx])
            pred = (weight.unsqueeze(-1) * bases[idx]).sum(1)
            ok = valid[idx]
            loss = ((1 - .5) * mse_fn(pred, target[idx]) + .5 * loss_fn(pred, target[idx]))[ok].mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += float(loss)
        print("timefuse epoch", epoch + 1, "loss %.5f" % (total / max(len(range(0, n, batch)), 1)),
              flush=True)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["favorita", "m5", "rossmann", "rohlik"])
    parser.add_argument("--panels", type=Path, default=ROOT / "data/clean")
    parser.add_argument("--output", type=Path, default=ROOT / "data/source_runs")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    folder = args.output / "chronos" / args.dataset
    cache = folder / "timefuse_features"
    cache.mkdir(parents=True, exist_ok=True)
    p = Panel(args.panels / (args.dataset + ".npz"))
    dev = np.flatnonzero(p.split == "dev")
    test = np.flatnonzero(p.split == "test")
    start = time.monotonic()
    # Build every feature shard before CUDA is initialised; forking after that deadlocks.
    (x, bases, mask, target), _ = build(p, folder, dev, args.workers, cache)
    (xt, bt, mt, _), _ = build(p, folder, test, args.workers, cache)
    import torch
    device = args.device if torch.cuda.is_available() else "cpu"
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1.
    x = (x - mean) / scale
    model = fit_fusor(x, bases, mask, target, device, args.epochs, args.batch)
    del x, bases, mask, target
    xt = (xt - mean) / scale
    base = folder / "timefuse"
    base.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        weight = model(torch.from_numpy(xt).to(device), torch.from_numpy(mt).to(device))
        pred = (weight.unsqueeze(-1) * torch.from_numpy(bt).to(device)).sum(1).cpu().numpy()
        mean_weight = weight.mean(0).cpu().numpy()
    (base / "weights.json").write_text(json.dumps(
        {"bases": BASES, "mean_weight": mean_weight.round(4).tolist()}))
    at = 0
    for w in test:
        d = dict(np.load(folder / "candidates" / (str(p.origins[w]) + ".npz")))
        rows = d["rows"]
        scale_w = np.maximum(d["mean"], 1.)[:, None]
        pred_w = np.maximum(np.minimum(pred[at:at + len(rows)], 5.) * scale_w, 0.)
        save_week(weekfile(base, p, w), rows=rows, series_id=p.series_id[rows], origin=p.origins[w],
                  target_dates=p.dates[p.pos[w] + np.arange(7)], forecast=pred_w,
                  picked=np.zeros(len(rows), bool), imported=False, tag="full0", seconds=0.)
        at += len(rows)
    seconds = time.monotonic() - start
    path = folder / "baselines_timing.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    saved["timefuse"] = seconds
    path.write_text(json.dumps(saved))
    print(args.dataset, "timefuse complete %.1fs" % seconds, flush=True)


if __name__ == "__main__":
    main()
