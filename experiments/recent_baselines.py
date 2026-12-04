"""Run recent literature baselines on the existing seven-day retail panel."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ahss.panel import FACTORS, Panel, save_week

CONTEXT = 56
HORIZON = 7
PAST = np.arange(-CONTEXT, 0)
DAYS = np.arange(HORIZON)


def known_factors(panel, origin, rows):
    offsets = np.r_[PAST, DAYS]
    dates = panel.dates[panel.pos[origin] + offsets].astype("datetime64[D]")
    weekday = (dates.astype(np.int64) + 3) % 7
    calendar = np.broadcast_to(np.eye(7, dtype=np.float32)[weekday].T,
                               (len(rows), 7, len(offsets)))
    factors = [panel.window(origin, rows, "factor1", offsets)[:, None, :],
               panel.window(origin, rows, "factor2", offsets)[:, None, :]]
    if panel.dataset == "rohlik":
        share = panel.window(origin, rows, "peer_share", offsets)[:, None, :]
        visible = np.isfinite(share)
        factors.extend([np.where(visible, share, 0), visible])
    return np.concatenate([calendar, *factors], axis=1).astype(np.float32)


def fit_bank(panel, rows, horizon):
    """Per-series weekly windows whose entire continuation is in the fit period."""
    first_dev = panel.pos[panel.split == "dev"].min()
    fit = np.flatnonzero((panel.split == "fit") & (panel.pos >= CONTEXT)
                         & (panel.pos + horizon <= first_dev))
    offsets = panel.pos[fit, None] + np.arange(-CONTEXT, horizon)
    windows = panel.y[rows[:, None, None], offsets[None, :, :]].astype(np.float32)
    valid = panel.reference[np.ix_(fit, rows)].T & np.isfinite(windows).all(axis=-1)
    return windows, valid


def pilot_rows(panel, rows, limit, horizon):
    if limit is None or len(rows) <= limit:
        return rows
    if horizon is None:
        return rows[:limit]
    supported = []
    count = 0
    for start in range(0, len(rows), 128):
        part = rows[start:start + 128]
        _, valid = fit_bank(panel, part, horizon)
        supported.append(part[valid.any(axis=1)])
        count += len(supported[-1])
        if count >= limit:
            break
    selected = np.concatenate(supported)[:limit]
    remaining = rows[~np.isin(rows, selected)][:limit - len(selected)]
    return np.sort(np.r_[selected, remaining])


def fit_scaler(panel, rows):
    stop = panel.pos[panel.split == "dev"].min()
    sales = panel.y[rows, :stop].astype(np.float64)
    known = np.isfinite(sales)
    count = known.sum(axis=1, keepdims=True).clip(1)
    mean = np.where(known, sales, 0).sum(axis=1, keepdims=True) / count
    variance = (np.where(known, sales - mean, 0) ** 2).sum(axis=1, keepdims=True) / count
    scale = np.where(variance > 0, np.sqrt(variance), 1)
    return mean.astype(np.float32), scale.astype(np.float32)


def znorm(values):
    return (values - values.mean(axis=-1, keepdims=True)) / values.std(
        axis=-1, keepdims=True).clip(1e-6)


def nearest(bank, query, valid, limit):
    if bank.shape[1] == 0:
        empty = (len(query), 0)
        return np.empty(empty, dtype=np.intp), np.empty(empty), np.zeros(len(query), dtype=int)
    difference = bank - query[:, None, :]
    scores = np.einsum("btd,btd->bt", difference, difference)
    scores[~valid] = np.inf
    index = np.argsort(scores, axis=1, kind="stable")[:, :limit]
    distances = np.take_along_axis(scores, index, axis=1)
    return index, distances, np.isfinite(distances).sum(axis=1)


class TiRex:
    history_horizon = None

    def __init__(self, args):
        import torch
        from tirex2 import TimeseriesType, load_model

        self.tensor = torch.from_numpy
        self.timeseries = TimeseriesType
        device = args.device
        if device.startswith("cuda:"):
            torch.cuda.set_device(int(device.split(":")[1]))
            device = "cuda"
        self.model = load_model(args.tirex_model, device=device)
        # The vendored Triton sLSTM kernel only compiles for blocks of >=16 series,
        # so its autotuner aborts on smaller batches. The Torch fallback is the
        # same recurrence in float32; select it unless explicitly overridden.
        backend = os.environ.get("TIREX_BACKEND", "torch")
        for module in self.model.modules():
            config = getattr(module, "config", None)
            if config is not None and getattr(config, "backend", None) is not None:
                config.backend = backend

    def predict(self, panel, origin, rows, query, bank):
        factors = known_factors(panel, origin, rows)
        tasks = [self.timeseries(target=self.tensor(y[None, :]), past_covariates=None,
                                 future_covariates=self.tensor(x))
                 for y, x in zip(query, factors)]
        output = np.asarray(self.model.forecast(tasks, prediction_length=HORIZON,
                                                output_type="numpy"))
        if output.shape != (len(query), 1, 9, HORIZON):
            raise ValueError(f"Unexpected TiRex-2 quantile tensor {output.shape}")
        return output[:, 0, 4, :]


class TSRAG:
    # ARM projects a fixed 64-day continuation in the released checkpoint.
    history_horizon = 64

    def __init__(self, args):
        import torch
        from chronos import ChronosPipeline
        from transformers import AutoConfig

        source = args.ts_rag_repo.resolve()
        if not (source / "models" / "ChronosBolt.py").is_file():
            source = source / "TS-RAG"
        sys.path.insert(0, str(source))
        from models.ChronosBolt import ChronosBoltModelForForecastingWithRetrieval

        self.torch = torch
        self.device = args.device
        self.embed_batch = args.embed_batch
        self.bolt_path = args.bolt_model
        self.encoder = ChronosPipeline.from_pretrained(args.ts_rag_encoder, device_map=args.device)
        self.encoder.model.eval()
        config = AutoConfig.from_pretrained(args.bolt_model)
        self.arm = ChronosBoltModelForForecastingWithRetrieval(config, augment="moe")
        checkpoint = torch.load(args.ts_rag_checkpoint, map_location="cpu", weights_only=True)
        state = checkpoint.get("state_dict", checkpoint)
        self.arm.load_state_dict({key.removeprefix("module."): value
                                  for key, value in state.items()}, strict=True)
        self.arm.to(args.device).eval()
        self.median = list(self.arm.chronos_config.quantiles).index(0.5)
        self.bolt = None

    def embed(self, rows):
        chunks = []
        with self.torch.inference_mode():
            for start in range(0, len(rows), self.embed_batch):
                x = self.torch.as_tensor(rows[start:start + self.embed_batch])
                embedding, _ = self.encoder.embed(x)
                chunks.append(embedding[:, -1].float().cpu().numpy())
        return np.concatenate(chunks)

    def index(self, panel, rows, windows, valid):
        hidden_size = self.encoder.model.model.config.d_model
        features = np.zeros((*valid.shape, hidden_size), dtype=np.float32)
        if valid.any():
            # Select positions in small batches to avoid a second copy of every window.
            row, pos = np.nonzero(valid)
            for start in range(0, len(row), self.embed_batch):
                part = slice(start, start + self.embed_batch)
                features[row[part], pos[part]] = self.embed(windows[row[part], pos[part], :CONTEXT])
        mean, scale = fit_scaler(panel, rows)
        return windows, valid, features, mean, scale

    def predict(self, panel, origin, rows, query, bank):
        windows, valid, features, mean, scale = bank
        index, distances, count = nearest(features, self.embed(query), valid, 10)
        standardized = (query - mean) / scale
        output = np.empty((len(query), HORIZON), dtype=np.float32)
        with self.torch.inference_mode():
            for n in np.unique(count):
                selected = np.flatnonzero(count == n)
                context = self.torch.as_tensor(standardized[selected], device=self.device)
                if n:
                    references = windows[selected[:, None], index[selected, :n]]
                    references = (references - mean[selected, None]) / scale[selected, None]
                    result = self.arm(context=context,
                                      retrieved_seq=self.torch.as_tensor(references, device=self.device),
                                      distances=self.torch.as_tensor(distances[selected, :n],
                                                                     device=self.device))
                    output[selected] = result.quantile_preds[:, self.median, :HORIZON].float().cpu().numpy()
                else:
                    if self.bolt is None:
                        from chronos import BaseChronosPipeline
                        self.bolt = BaseChronosPipeline.from_pretrained(
                            self.bolt_path, device_map=self.device)
                    _, median = self.bolt.predict_quantiles(
                        context.cpu(), prediction_length=HORIZON, quantile_levels=[0.5])
                    output[selected] = median.float().cpu().numpy()
        return output * scale + mean


class AlignRAG:
    history_horizon = HORIZON

    def __init__(self, args):
        import torch
        from chronos import Chronos2Pipeline

        sys.path.insert(0, str(args.align_rag_repo.resolve()))
        from align import aligner
        from utils import mmr_select

        self.torch = torch
        self.device = args.device
        self.model_batch = args.align_model_batch
        self.align = aligner("fft")
        self.mmr = mmr_select
        self.model = Chronos2Pipeline.from_pretrained(args.chronos2_model, device_map=args.device)

    @staticmethod
    def index(panel, rows, windows, valid):
        features = znorm(np.where(valid[:, :, None], windows[:, :, :CONTEXT], 0))
        return windows, valid, features

    def aligned_context(self, query, references, distances):
        """Use the author's FFT alignment and MMR with Chronos-2 group attention."""
        torch = self.torch
        query = torch.as_tensor(query, device=self.device)
        references = torch.as_tensor(references, device=self.device)
        distances = torch.as_tensor(distances, device=self.device)
        size = min(10, references.shape[1])
        selection = self.mmr(query, references, distances, size, 0.3)
        full = self.align(query, references)
        chosen = torch.gather(full, 1, selection[..., None].expand(-1, -1, full.shape[-1]))
        tau = (distances.median(dim=1, keepdim=True).values / 5).clamp_min(1e-6)
        blend = (torch.softmax(-distances / tau, dim=1)[..., None] * full[:, :, CONTEXT:]).sum(1)
        return chosen.cpu().numpy(), blend.cpu().numpy()

    def median(self, tasks):
        q, _ = self.model.predict_quantiles(
            tasks, prediction_length=HORIZON, quantile_levels=[0.5],
            context_length=CONTEXT, batch_size=self.model_batch, cross_learning=False,
        )
        return np.stack([x[0, :, 0].cpu().numpy() for x in q])

    def predict(self, panel, origin, rows, query, bank):
        windows, valid, features = bank
        index, distances, count = nearest(features, znorm(query), valid, 20)
        known = known_factors(panel, origin, rows)
        base = []
        for history, factors in zip(query, known):
            past = {f"factor{i}": y[:CONTEXT] for i, y in enumerate(factors)}
            future = {f"factor{i}": y[CONTEXT:] for i, y in enumerate(factors)}
            base.append(dict(target=history, past_covariates=past, future_covariates=future))
        original = self.median(base)
        output = original.copy()
        for n in np.unique(count[count > 0]):
            selected = np.flatnonzero(count == n)
            references = windows[selected[:, None], index[selected, :n]]
            with self.torch.inference_mode():
                aligned, blend = self.aligned_context(query[selected], references,
                                                      np.sqrt(distances[selected, :n]))
            tasks = []
            for row, probes in zip(selected, aligned):
                source = base[row]
                past = source["past_covariates"].copy()
                future = source["future_covariates"].copy()
                for j, probe in enumerate(probes):
                    history = probe[:CONTEXT].copy()
                    # Keep 2 full-context and up to 8 dense demonstrations per query.
                    if j >= 2:
                        history[:-32] = np.nan
                    past[f"demo{j}"] = history
                    future[f"demo{j}"] = probe[CONTEXT:]
                tasks.append(dict(target=query[row], past_covariates=past, future_covariates=future))
            output[selected] = .85 * (.60 * self.median(tasks) + .40 * original[selected]) + .15 * blend
        return output


MODELS = {"ts_rag": TSRAG, "align_rag": AlignRAG, "tirex2": TiRex}


def run(args):
    p = Panel(args.panels / f"{args.dataset}.npz")
    origins = np.flatnonzero(p.split == args.split)
    if args.max_origins is not None:
        origins = origins[:args.max_origins]
    if args.shard:
        idx, count = args.shard
        origins = origins[idx::count]
    pilot = args.split == "dev" or args.max_origins is not None or args.max_series is not None
    root = args.output / ("pilot" if pilot else "chronos") / args.dataset / args.method
    origin_files = {int(w): root / f"{p.origins[w]}.npz" for w in origins}
    origin_files = {w: path for w, path in origin_files.items() if args.overwrite or not path.exists()}
    model_class = MODELS[args.method]
    horizon = model_class.history_horizon
    eligible = {w: pilot_rows(p, np.flatnonzero(p.eligible[w]), args.max_series, horizon)
                for w in origin_files}
    active = np.unique(np.concatenate(list(eligible.values()))) if eligible else np.empty(0, int)
    if not len(active):
        return
    model = model_class(args)
    forecasts = {w: np.full((len(rows), HORIZON), np.nan, dtype=np.float32) for w, rows in eligible.items()}
    support = {w: np.zeros(len(rows), dtype=np.int32) for w, rows in eligible.items()} if horizon else {}
    seconds = dict.fromkeys(origin_files, 0.0)
    indexing = 0.0
    for start in range(0, len(active), args.batch):
        members = active[start:start + args.batch]
        if horizon is not None:
            timer = time.monotonic()
            windows, valid = fit_bank(p, members, horizon)
            bank = model.index(p, members, windows, valid)
            indexing += time.monotonic() - timer
        for w, rows in eligible.items():
            lo, hi = np.searchsorted(rows, [members[0], members[-1] + 1])
            if lo == hi:
                continue
            part = rows[lo:hi]
            timer = time.monotonic()
            query = p.window(w, part, "y", PAST).astype(np.float32)
            if not np.isfinite(query).all():
                raise ValueError(f"Invalid query history for {p.origins[w]}")
            bank_part = None
            if horizon is not None:
                positions = np.searchsorted(members, part)
                bank_part = tuple(array[positions] for array in bank)
                support[w][lo:hi] = valid[positions].sum(axis=1)
            result = model.predict(p, w, part, query, bank_part)
            if result.shape != (len(part), HORIZON) or not np.isfinite(result).all():
                raise ValueError(f"Invalid {args.method} forecast for {p.origins[w]}")
            forecasts[w][lo:hi] = np.maximum(result, 0)
            seconds[w] += time.monotonic() - timer
        if start == 0 or (start // args.batch + 1) % 25 == 0:
            print(f"{args.dataset} {args.method}: {start + len(members)}/{len(active)} series", flush=True)
    for w, path in origin_files.items():
        rows = eligible[w]
        diagnostics = {}
        if horizon is not None:
            counts = support[w]
            supported = int(np.count_nonzero(counts))
            diagnostics["fit_candidates"] = counts
            print(f"{args.dataset} {args.method} {p.origins[w]}: "
                  f"{supported}/{len(rows)} with retrieval, {len(rows) - supported} fallback", flush=True)
        save_week(path, rows=rows, series_id=p.series_id[rows], origin=p.origins[w],
                  target_dates=p.dates[p.pos[w] + DAYS], forecast=forecasts[w],
                  picked=np.zeros(len(rows), dtype=bool), imported=False, tag="full0",
                  seconds=seconds[w] + indexing / len(origin_files), **diagnostics)
    print(f"{args.dataset} {args.method}: {len(origin_files)} origins in {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=FACTORS)
    parser.add_argument("--method", choices=MODELS, required=True)
    parser.add_argument("--panels", type=Path, default=ROOT / "data/clean")
    parser.add_argument("--output", type=Path, default=ROOT / "data/source_runs")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--max-origins", type=int)
    parser.add_argument("--max-series", type=int)
    parser.add_argument("--shard", metavar=("INDEX", "TOTAL"), type=int, nargs=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--embed-batch", type=int, default=256)
    parser.add_argument("--align-model-batch", type=int, default=256,
                        help="maximum Chronos-2 variates per forward pass")
    parser.add_argument("--ts-rag-repo", type=Path)
    parser.add_argument("--ts-rag-checkpoint", type=Path)
    parser.add_argument("--ts-rag-encoder", default="amazon/chronos-t5-base")
    parser.add_argument("--bolt-model", default="amazon/chronos-bolt-base")
    parser.add_argument("--align-rag-repo", type=Path)
    parser.add_argument("--chronos2-model", default=str(ROOT / "data/weights/chronos-2"))
    parser.add_argument("--tirex-model", default="NX-AI/TiRex-2")
    args = parser.parse_args()
    if min(value for value in (args.batch, args.embed_batch, args.align_model_batch,
                               args.max_series, args.max_origins)
           if value is not None) < 1:
        parser.error("batch sizes and pilot limits must be positive")
    if args.shard and not 0 <= args.shard[0] < args.shard[1]:
        parser.error("--shard expects 0 <= INDEX < TOTAL")
    if args.method == "ts_rag" and not (args.ts_rag_repo and args.ts_rag_checkpoint):
        parser.error("TS-RAG requires --ts-rag-repo and --ts-rag-checkpoint")
    if args.method == "align_rag" and not args.align_rag_repo:
        parser.error("Align-RAG requires --align-rag-repo")
    run(args)


if __name__ == "__main__":
    main()
