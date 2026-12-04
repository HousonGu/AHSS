"""Run one four-dataset protocol on a cleaned panel."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ahss.panel import Backbone, Panel, FACTORS, save_week
from ahss.candidates import candidate_budgets, candidates, WEEK
from ahss.learning import Gate, Regression, direct_design, robust_target, source
from ahss.fusion import FusionModel
from ahss.balance import GRID, fit_scales
from ahss.experiments import (ALTERNATE_BACKBONES, CACHE_ONLY, EXTRA_PENALTIES, LOCAL, SHARED_GATE,
                                  SUPPLEMENT, candidate_tag, choose_grid, extra_penalties)
from ahss.local import ResidualMemory
from report import validate_forecast


def weekfile(folder, panel, w):
    return folder / (str(panel.origins[w])+".npz")


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def alternate_forecast(args, panel, w, rows):
    directory = args.backbone_forecasts / args.backbone / panel.dataset
    path = weekfile(directory, panel, w)
    with np.load(path, allow_pickle=False) as data:
        forecast = validate_forecast(data, panel, w, rows)
    if (forecast < 0).any():
        raise ValueError(f"Negative backbone prediction in {path}")
    return forecast


def validate_main_cache(panel, weeks, weekly):
    for w in weeks:
        path = weekfile(weekly, panel, w)
        with np.load(path, allow_pickle=False) as d:
            rows = np.flatnonzero(panel.eligible[w])
            if not np.array_equal(rows, d["rows"]):
                raise ValueError(f"Cached query rows differ: {path}")
            if "series_id" in d and not np.array_equal(panel.series_id[rows], d["series_id"]):
                raise ValueError(f"Cached series IDs differ: {path}")
            b = d["b"]
            if b.shape != (len(rows), len(WEEK)) or not np.isfinite(b).all() or (b < 0).any():
                raise ValueError(f"Cached backbone predictions are invalid: {path}")
            for slot in (1, 2):
                expected = panel.window(w, rows, f"factor{slot}", WEEK)
                if not np.array_equal(expected, d[f"f{slot}"], equal_nan=True):
                    raise ValueError(f"Cached factor{slot} differs from the panel: {path}")
            # Old caches do not contain IDs. Validate the summary of the
            # ordered sales history as well as the cached row positions.
            past = panel.window(w, rows, "y", np.arange(-56, 0))
            if not np.allclose(past.mean(1), d["mean"], rtol=1e-6, atol=1e-7):
                raise ValueError(f"Cached history differs from the cleaned panel: {path}")
            if not np.allclose(past.std(1), d["std"], rtol=1e-6, atol=1e-7):
                raise ValueError(f"Cached history differs from the cleaned panel: {path}")


def common_history(panel, days=84):
    eligible = np.zeros_like(panel.eligible)
    before = np.arange(-days, 0)
    origins = {origin: i for i, origin in enumerate(panel.origins)}
    for w, origin in enumerate(panel.origins):
        if panel.pos[w] < days:
            continue
        rows = np.flatnonzero(panel.eligible[w])
        if panel.dataset == "m5":
            # Pre-listing M5 sales are zero rather than missing. The existing
            # 56-day listing mask 28 days earlier yields an 84-day mask.
            earlier = origins.get(origin - np.timedelta64(days - 56, "D"))
            if earlier is None:
                continue
            rows = rows[panel.eligible[earlier, rows]]
        valid = np.isfinite(panel.window(w, rows, "y", before)).all(1)
        eligible[w, rows[valid]] = True
    return eligible


def save_prediction(path, p, w, rows, pred, picked, tag, started, imported=False):
    if pred.shape != (len(rows), len(WEEK)) or not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError(f"Invalid predictions at {path}")
    save_week(path, rows=rows, series_id=p.series_id[rows], origin=p.origins[w],
              target_dates=p.dates[p.pos[w] + WEEK], forecast=pred, picked=picked,
              imported=imported, tag=tag, seconds=time.monotonic() - started)


def prepare_candidates(args, folder, panel_file, p, weeks):
    config = dict(panel=str(panel_file.resolve()),size=panel_file.stat().st_size,
                  mtime=panel_file.stat().st_mtime_ns,model=str(args.model.resolve()),quick=args.quick,
                  backbone=args.backbone,batch=args.batch,
                  ref_dir=str(args.ref_dir.resolve()) if args.ref_dir else None)
    meta = folder/"inputs.json"
    if meta.exists() and json.loads(meta.read_text())!=config:
        raise ValueError("Inputs changed; choose a new --output directory or validate --reuse-candidates")
    with NamedTemporaryFile(mode="w",dir=folder,delete=False) as tmp:
        json.dump(config,tmp)
    os.replace(tmp.name,meta)
    weekly = folder/"candidates"
    pipe = Backbone(args.model,args.device,args.batch)
    for w in weeks:
        path = weekfile(weekly,p,w)
        if path.exists():
            continue
        rows = np.flatnonzero(p.eligible[w])
        start = time.monotonic()
        b = (p.window(w,rows,"y",np.arange(-7,0)) if args.backbone=="seasonal"
             else pipe.predict(p,w,rows))
        inference = time.monotonic()-start
        start = time.monotonic()
        record = candidates(p,w,rows,b)
        save_week(path, **record, series_id=p.series_id[rows],
                  seconds=np.array([inference,time.monotonic()-start]))
        print(p.dataset,p.origins[w],len(rows),"series",flush=True)


def prepare_variant(args, p, weeks, choices, base_weekly, destinations):
    for w in weeks:
        paths = {budget: weekfile(directory, p, w) for budget, directory in destinations.items()}
        pending = {budget: path for budget, path in paths.items() if not path.exists()}
        if not pending:
            continue
        start = time.monotonic()
        rows = np.flatnonzero(p.eligible[w])
        with np.load(weekfile(base_weekly, p, w), allow_pickle=False) as original:
            base_rows = original["rows"]
            indices = np.searchsorted(base_rows, rows)
            if (indices >= len(base_rows)).any() or not np.array_equal(base_rows[indices], rows):
                raise ValueError(f"Variant rows missing from the base cache at {p.origins[w]}")
            backbone = original["b"][indices]
            shape_reference = {key: original[key][indices] for key in ("shape", "factor_ref", "factor_dist")}
        index = choices[w]["full"]
        records = candidate_budgets(p, w, rows, backbone, pending, activity_lookback=args.activity_lookback,
                                    shape_reference=shape_reference, penalties={f"full{index}": GRID[index]})
        seconds = np.array([0., time.monotonic()-start])
        for budget, path in pending.items():
            save_week(path, **records[budget], seconds=seconds)
        print(p.dataset, p.origins[w], len(rows), "sensitivity series", flush=True)


def prepare_extras(p, weeks, choices, weekly, extra_weekly, methods):
    for w in weeks:
        terms = extra_penalties(methods, choices[w])
        pooled = "pooled" in methods
        if not terms and not pooled:
            return
        index = choices[w]["full"]
        all_terms = dict(terms)
        if pooled:
            all_terms[f"full{index}"] = GRID[index]
        path = weekfile(extra_weekly, p, w)
        expected = [prefix + side for prefix in terms for side in ("own", "other")]
        if pooled:
            expected.append(f"full{index}pool")
        saved = load(path) if path.exists() else {}
        if all(key in saved and key+"_x" in saved for key in expected):
            continue
        with np.load(weekfile(weekly, p, w), allow_pickle=False) as base:
            rows, backbone = base["rows"], base["b"]
            shape_reference = {key: base[key] for key in ("shape", "factor_ref", "factor_dist")}
        record = candidates(p, w, rows, backbone, shape_reference=shape_reference,
                            penalties=all_terms, include_pool=pooled)
        saved.update({key: record[key] for value in expected for key in (value, value+"_x")})
        saved["rows"] = rows
        save_week(path, **saved)
        print(p.dataset, p.origins[w], "additional activity references", flush=True)


def import_reference(path, p, w, rows):
    origin = str(p.origins[w])
    file = path
    df = pd.read_parquet(file)
    for col in ("origin","target_date"):
        df[col] = pd.to_datetime(df[col]).dt.strftime("%Y-%m-%d")
    df["series_id"] = df.series_id.astype(str)
    keys = ["origin","series_id","target_date"]
    idx = pd.MultiIndex.from_product([[origin],p.series_id[rows],
        p.dates[p.pos[w]+WEEK].astype(str)],names=keys)
    column = next((c for c in ("factor_ref","soft_history","forecast") if c in df), None)
    if column is None:
        raise ValueError(f"Expected a reference forecast column in {file}")
    s = df.set_index(keys)[column]
    if not s.index.is_unique or len(s)!=len(idx) or not idx.isin(s.index).all():
        raise ValueError(f"Reference prediction keys differ in {file}")
    result = s.reindex(idx).to_numpy(float).reshape(-1,7)
    if not np.isfinite(result).all() or (result<0).any():
        raise ValueError(f"Invalid imported forecast: {file}")
    return result


def run(args, folder, base_folder):
    panel_file = args.panels/(args.dataset+".npz")
    p = Panel(panel_file,args.quick)
    p.condition_scales = fit_scales(p)
    dev,test = [np.flatnonzero(p.split==s) for s in ("dev","test")]
    if not len(dev) or not len(test) or np.any(np.diff(p.origins[np.r_[dev,test]]) < np.timedelta64(7,"D")):
        raise ValueError("Invalid chronological split")
    baselines = ["ets","sarima","ridge","xgboost","lightgbm","lightgbm_resid","timefuse","seasonal_naive"]
    methods = ["direct","fixed","dynamic","factor_ref","equal_linear","equal_local","balanced_linear",
               "k1","k16","lambda_alt","gamma_alt"]
    if p.dataset=="rohlik":
        methods.append("nopeer")
    known = methods + list(SUPPLEMENT) + (baselines if args.evaluate_only else [])
    if args.methods:
        unknown = sorted(set(args.methods)-set(known))
        if unknown:
            raise ValueError(f"Unknown methods: {unknown}")
        methods = [m for m in known if m in set(args.methods)]
    if args.evaluate_only:
        saved = {}
        extra = folder/"baselines_timing.json"
        if extra.exists():
            saved = json.loads(extra.read_text())
        timing = {}
        for method in methods:
            seconds = float(saved.get(method, 0.))
            state_path = folder/method/"state.npz"
            if state_path.exists():
                with np.load(state_path) as state:
                    seconds += float(state["seconds"])
            for w in test:
                path = weekfile(folder/method,p,w)
                if path.exists():
                    with np.load(path) as week:
                        seconds += float(week["seconds"])
            timing[method] = seconds
        from report import evaluate
        evaluate(p,folder,test,methods,timing,formal=not args.quick and args.backbone=="chronos")
        return
    alternate = args.backbone in ALTERNATE_BACKBONES
    cache_folder = args.shared_candidate_runs / p.dataset if alternate else base_folder
    base_weekly = cache_folder/"candidates"
    weekly = base_weekly if alternate else folder/"candidates"
    extra_weekly = folder/"candidates_extra"
    weeks = np.r_[dev,test]
    if args.shard:
        index,total = (int(v) for v in args.shard.split("/"))
        if not 0 <= index < total:
            raise ValueError("Shard index must be smaller than its total")
        weeks = weeks[slice(index,None,total)]
    variant = folder != base_folder
    if alternate:
        validate_main_cache(p, weeks, base_weekly)
    elif args.reuse_candidates or variant or args.prepare_case_counts:
        meta = base_folder/"inputs.json"
        if meta.exists():
            existing = json.loads(meta.read_text())
            if existing.get("backbone", args.backbone) != args.backbone or existing.get("quick", args.quick) != args.quick:
                raise ValueError(f"Cached backbone or run scope differs: {meta}")
        validate_main_cache(p, weeks, base_weekly)
    else:
        prepare_candidates(args, folder, panel_file, p, weeks)
    if args.candidates_only and not variant and not args.prepare_case_counts:
        return
    choices_path = cache_folder/"choices.json"
    if choices_path.exists():
        choices = {int(k):v for k,v in json.loads(choices_path.read_text()).items()}
    else:
        choices = choose_grid(p,dev,test,base_weekly)
        if not alternate:
            with NamedTemporaryFile(mode="w",dir=base_folder,delete=False) as tmp:
                json.dump({str(k):v for k,v in choices.items()},tmp)
            os.replace(tmp.name,choices_path)
    if args.common_lookback:
        p.eligible = common_history(p)
        p.reference &= p.eligible
    if args.prepare_case_counts:
        destinations = {k: base_folder/"sensitivity"/f"k{k}"/"candidates" for k in (2, 4, 16)}
        prepare_variant(args, p, weeks, choices, base_weekly, destinations)
        return
    if variant:
        prepare_variant(args, p, weeks, choices, base_weekly, {args.candidate_count: weekly})
    if args.candidates_only:
        return
    prepare_extras(p, weeks, choices, weekly, extra_weekly, methods)
    timing = {}
    for method in methods:
        start = time.monotonic()
        if method in CACHE_ONLY:
            for w in test:
                week_start = time.monotonic()
                with np.load(weekfile(weekly, p, w), allow_pickle=False) as d:
                    rows = d["rows"]
                    pred = alternate_forecast(args, p, w, rows) if alternate else d["b"]
                save_prediction(weekfile(folder/method, p, w), p, w, rows, pred,
                                np.zeros(len(rows), bool), "full", week_start)
            timing[method] = time.monotonic()-start
            print(args.dataset,method,"complete",flush=True)
            continue
        memory = ResidualMemory() if method in LOCAL else None
        reg = Regression()
        gate = Gate(len(p.series_id), constant=(method=="constant_fusion"))
        ref_inputs = {}
        if method=="factor_ref" and args.ref_dir:
            for w in test:
                file = args.ref_dir/p.dataset/(str(p.origins[w])+".parquet")
                if file.exists():
                    ref_inputs[w] = file
        fully_imported = len(ref_inputs)==len(test)
        state_path = folder/method/"state.npz"
        model_path = folder/method/"gate.json"
        selector = SHARED_GATE.get(method, method)
        shared_gate = method in SHARED_GATE
        if shared_gate:
            state = load(folder/"dynamic"/"state.npz")
            gate.sums,gate.counts = state["sums"],state["counts"]
            gate.model = FusionModel.load(folder/"dynamic"/"gate.json")
        resume = state_path.exists() and not fully_imported and not shared_gate
        if resume:
            state = load(state_path)
            if memory is not None:
                memory.restore(state)
            if state["gram"].size:
                reg.gram,reg.cross = state["gram"],state["cross"]
            reg.total = float(state["total"])
            if method!="direct":
                gate.sums,gate.counts = state["sums"],state["counts"]
                gate.model = FusionModel.load(model_path)
        for w in (test if resume or fully_imported or shared_gate else np.r_[dev,test]):
            tag = candidate_tag(method,choices[w])
            train = p.split[w]=="dev"
            pred_path = weekfile(folder/method,p,w)
            imported = w in ref_inputs
            if shared_gate:
                dynamic_path = weekfile(folder/"dynamic", p, w)
                with np.load(dynamic_path, allow_pickle=False) as original:
                    if str(original["tag"]) != tag:
                        raise ValueError(f"Shared-gate candidate tag differs from the reference at {dynamic_path}")
            if resume and not train and pred_path.exists() and not imported:
                with np.load(pred_path) as saved:
                    if not bool(saved["imported"]):
                        continue
            week_start = time.monotonic()
            d = load(weekfile(weekly,p,w))
            rows = d["rows"]
            if alternate:
                d["b"] = alternate_forecast(args, p, w, rows)
                for side in ("own", "other"):
                    key = tag + side
                    missing = d[key + "_x"][:, 0] == 0
                    d[key][missing] = d["b"][missing]
            extra = method in EXTRA_PENALTIES
            if extra or method == "pooled":
                sources = ("own", "other") if extra else ("pool",)
                keys = [tag + side for side in sources]
                with np.load(weekfile(extra_weekly, p, w), allow_pickle=False) as saved:
                    if not np.array_equal(rows, saved["rows"]):
                        raise ValueError(f"Additional candidate cache rows differ at {p.origins[w]}")
                    d.update({key: saved[key] for value in keys for key in (value, value+"_x")})
            y = p.window(w,rows,"y",WEEK) if train else None
            picked = np.zeros(len(rows),dtype=bool)
            if imported:
                pred = import_reference(ref_inputs[w],p,w,rows)
            elif method=="direct":
                x = direct_design(d)
                scale = np.maximum(d["mean"][:,None],1)
                if train:
                    delta = ((y-d["b"])/scale).ravel()
                    ok = np.isfinite(delta)
                    reg.update(x[ok],robust_target(delta)[ok])
                else:
                    pred = np.maximum(d["b"]+reg.predict(x).reshape(-1,7)*scale,0)
            else:
                if method=="factor_ref":
                    factor,dist = d["factor_ref"],d["factor_dist"]
                elif method == "shape_only":
                    # Equal reference inputs leave only β active in the fitted gate.
                    factor, dist = d["shape"], np.zeros((len(rows), 2))
                    empty = d[tag+"own_x"][:,0]+d[tag+"other_x"][:,0]==0
                    factor[empty] = d["b"][empty]
                elif method == "pooled":
                    factor, stats = d[tag+"pool"], d[tag+"pool_x"]
                    dist = stats[:,3:5]
                    d["shape"][stats[:,0]==0] = d["b"][stats[:,0]==0]
                else:
                    factor,picked = source(d,tag,selector,reg,y,memory,LOCAL.get(method,4))
                    stats = np.where(picked[:,None],d[tag+"other_x"],d[tag+"own_x"])
                    dist = stats[:,3:5]
                    empty = d[tag+"own_x"][:,0]+d[tag+"other_x"][:,0]==0
                    if not args.common_lookback:
                        d["shape"][empty] = d["b"][empty]
                if method == "activity_only":
                    # Keep factor-derived features and fit a B+activity gate.
                    d["shape"] = factor
                if len(rows):
                    features,parts = gate.design(d,p.dataset,factor,dist,y)
                if train and w==dev[-1]:
                    gate.fit()
                if not train:
                    pred = (gate.model.predict(features,*parts.reshape(-1,3).T)[0].reshape(-1,7)
                            if len(rows) else d["b"])
            if train and w==dev[-1]:
                if method!="direct":
                    model_path.parent.mkdir(parents=True,exist_ok=True)
                    gate.model.save(model_path)
                save_week(state_path,gram=reg.gram if reg.gram is not None else [],
                          cross=reg.cross if reg.cross is not None else [],total=reg.total,
                          sums=gate.sums,counts=gate.counts,seconds=time.monotonic()-start,
                          **(memory.snapshot() if memory is not None else {}))
            if not train:
                save_prediction(pred_path, p, w, rows, pred, picked, tag, week_start, imported)
        training_seconds = 0.
        if not fully_imported and not shared_gate:
            with np.load(state_path) as saved:
                training_seconds = float(saved["seconds"])
        timing[method] = training_seconds
        for w in test:
            with np.load(weekfile(folder/method,p,w)) as saved:
                timing[method] += float(saved["seconds"])
        print(args.dataset,method,"complete",flush=True)
    if args.skip_evaluate or variant:
        return
    from report import evaluate
    evaluate(p,folder,test,methods,timing,formal=not args.quick and args.backbone=="chronos")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=FACTORS)
    parser.add_argument("--panels",type=Path,default=ROOT/"data/clean")
    parser.add_argument("--model",type=Path,default=ROOT/"data/weights/chronos-2")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch",type=int,default=128)
    parser.add_argument("--output",type=Path,default=ROOT/"data/source_runs")
    parser.add_argument("--reference-dir",dest="ref_dir",type=Path)
    parser.add_argument("--backbone",choices=["chronos","seasonal",*ALTERNATE_BACKBONES],default="chronos")
    parser.add_argument("--backbone-forecasts",type=Path,
                        help="alternate forecast root containing BACKBONE/DATASET/ORIGIN.npz")
    parser.add_argument("--shared-candidate-runs",type=Path,
                        help="existing Chronos-2 run root containing DATASET/candidates/")
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--methods",nargs="+")
    parser.add_argument("--shard")
    parser.add_argument("--candidates-only",action="store_true")
    parser.add_argument("--skip-evaluate",action="store_true")
    parser.add_argument("--evaluate-only",action="store_true")
    parser.add_argument("--concurrent",action="store_true")
    parser.add_argument("--reuse-candidates",action="store_true",
                        help="validate existing weekly caches and reuse their backbone predictions")
    parser.add_argument("--candidate-count",type=int,choices=[2,4,8,16],default=8,
                        help="maximum activity references per source")
    parser.add_argument("--prepare-case-counts",action="store_true",
                        help="generate the K=2,4,16 candidate caches with one weekly ranking pass")
    parser.add_argument("--activity-lookback",type=int,choices=[28,56,84],default=56,
                        help="days of sales used for activity-reference matching")
    parser.add_argument("--common-lookback",action="store_true",
                        help="restrict activity candidate and query eligibility to a common 84-day history")
    args=parser.parse_args()
    if args.backbone in ALTERNATE_BACKBONES:
        if not args.backbone_forecasts or not args.shared_candidate_runs:
            parser.error("alternate backbones require --backbone-forecasts and --shared-candidate-runs")
        if (set(args.methods or ()) != {"dynamic", "backbone"} or not args.skip_evaluate
                or args.evaluate_only or args.candidates_only or args.shard or args.concurrent
                or args.reuse_candidates or args.prepare_case_counts or args.common_lookback
                or args.candidate_count != 8):
            parser.error("alternate backbones run with --methods dynamic backbone --skip-evaluate")
    elif args.backbone_forecasts or args.shared_candidate_runs:
        parser.error("external forecasts and shared candidates require an alternate backbone")
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.activity_lookback != 56 and not args.common_lookback:
        parser.error("non-default --activity-lookback requires --common-lookback")
    if args.candidate_count != 8 and args.common_lookback:
        parser.error("change one sensitivity parameter at a time")
    if args.prepare_case_counts and (args.candidate_count != 8 or args.common_lookback or args.evaluate_only):
        parser.error("--prepare-case-counts is independent of single-variant runs and evaluation")
    run_kind = Path("quick") / args.backbone if args.quick and args.backbone in ALTERNATE_BACKBONES else (
        "quick" if args.quick else args.backbone)
    base_folder=args.output/run_kind/args.dataset
    folder=base_folder
    if args.common_lookback:
        folder=base_folder/"sensitivity"/f"l{args.activity_lookback}_common84"
    elif args.candidate_count != 8:
        folder=base_folder/"sensitivity"/f"k{args.candidate_count}"
    if folder != base_folder:
        if args.evaluate_only:
            parser.error("use audit_metrics.py to score the explicit sensitivity sample")
        if args.methods not in (None, ["dynamic"]):
            parser.error("sensitivity candidate variants support --methods dynamic")
        args.methods = ["dynamic"]
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"run.lock").open("a") as lock:
        if not args.concurrent:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,folder,base_folder)


if __name__=="__main__":
    main()
