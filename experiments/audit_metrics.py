"""Recompute pooled WAPE and MAE on shared test keys and check a legacy summary."""
import argparse
from datetime import date, datetime
from decimal import Decimal
import json
from pathlib import Path
import re
import sys

import numpy as np

from report import DATASETS, EXPECTED, GROUPS, TEST_DATES, interval, method_name
from report import PAIRED_TARGET, SHARED_GATE, number, summary_metrics, validate_forecast

ROOT = Path(__file__).resolve().parents[1]
DAYS = np.arange(7)
KEYS = ["origin", "series_id", "target_date"]
LEGACY_NAMES = {
    "ETS": "ets", "SARIMA": "sarima", "XGBoost": "xgboost", "LightGBM": "lightgbm",
    "LightGBM residual": "lightgbm_resid", "TimeFuse ICML 2025": "timefuse",
    "固定来源": "fixed", "环境因素直接修正": "direct", "完整方法（本文）": "dynamic",
}
PAIR_METHODS = (
    "fixed", "direct", "backbone", "fixed_own", "fixed_other", "pooled",
    "lightgbm_resid", "factor_ref", "pfrp", "pir", "saraf", "raf", "ts_rag", "align_rag", "tirex2", "raft",
    *SHARED_GATE,
)


def read_summary(path):
    """Extract the recorded metrics without changing their published precision."""
    if path is None:
        return {}
    text = path.read_text()
    start = re.search(r"^### 对比实验.*$", text, re.M)
    if not start:
        raise ValueError(f"No comparison section in {path}")
    section = text[start.end():].split("\n### ", 1)[0]
    records = {}
    for row in section.splitlines():
        if not row.startswith("|"):
            continue
        name, *cells = [part.strip() for part in row.strip("|").split("|")]
        if name not in LEGACY_NAMES:
            continue
        if len(cells) != 8:
            raise ValueError(f"Expected eight result cells for {name} in {path}")
        values = [Decimal(value) for value in cells]
        records[LEGACY_NAMES[name]] = dict(zip(DATASETS, zip(values[::2], values[1::2])))
    if not records:
        raise ValueError(f"No known comparison rows in {path}")
    return records


def rounding_step(value):
    return Decimal(1).scaleb(value.as_tuple().exponent)


def inferred_mean(wape, mae):
    """Recover the possible mean actual sales from two rounded pooled metrics."""
    step_wape, step_mae = rounding_step(wape)/2, rounding_step(mae)/2
    if wape <= step_wape:
        return None
    return {
        "point": float(100*mae/wape),
        "min": float(100*max(mae-step_mae, 0)/(wape+step_wape)),
        "max": float(100*(mae+step_mae)/(wape-step_wape)),
    }


def check_summary(summary, datasets):
    checks = {}
    for dataset in datasets:
        inferred = {
            method: inferred_mean(*metrics[dataset]) for method, metrics in summary.items()
        }
        ranges = [bounds for bounds in inferred.values() if bounds is not None]
        if ranges:
            first = max(bounds["min"] for bounds in ranges)
            last = min(bounds["max"] for bounds in ranges)
            checks[dataset] = {
                "common_mean_possible": first <= last,
                "inferred_means": inferred,
            }
    return checks


def parquet_filter(column, origin):
    import pyarrow as pa
    import pyarrow.dataset as ds

    field = ds.field("origin")
    if pa.types.is_timestamp(column):
        point = datetime.fromisoformat(origin)
    elif pa.types.is_date(column):
        point = date.fromisoformat(origin)
    elif pa.types.is_dictionary(column):
        return field.cast(pa.string()) == origin
    elif pa.types.is_string(column) or pa.types.is_large_string(column):
        point = origin
    else:
        raise ValueError(f"Unsupported Parquet origin type {column}")
    return field == pa.scalar(point, type=column)


def parquet_forecast(path, column, p, w, rows, truth, weekly):
    import pandas as pd
    import pyarrow.dataset as ds

    source = ds.dataset(path, format="parquet")
    names = [*KEYS, column]
    if "actual" in source.schema.names:
        names.append("actual")
    predicate = None if weekly else parquet_filter(source.schema.field("origin").type, str(p.origins[w]))
    frame = source.to_table(columns=names, filter=predicate).to_pandas()
    if frame[KEYS].isna().any(axis=None):
        raise ValueError(f"Missing key in {path} at {p.origins[w]}")
    for name in ("origin", "target_date"):
        frame[name] = pd.to_datetime(frame[name], errors="raise")
    frame["series_id"] = frame["series_id"].astype(str)
    dates = pd.to_datetime(p.dates[p.pos[w] + DAYS])
    expected = pd.MultiIndex.from_product(
        [[pd.Timestamp(p.origins[w])], p.series_id[rows].astype(str), dates], names=KEYS,
    )
    frame = frame.set_index(KEYS)
    if len(frame) != len(expected) or not frame.index.is_unique or not expected.isin(frame.index).all():
        raise ValueError(f"Parquet keys differ in {path} at {p.origins[w]}")
    aligned = frame.reindex(expected)
    if "actual" in aligned and not np.allclose(
        aligned["actual"].to_numpy(float), truth.ravel(), atol=1e-6, rtol=1e-7,
    ):
        raise ValueError(f"Actuals differ in {path} at {p.origins[w]}")
    forecast = aligned[column].to_numpy(float).reshape(-1, 7)
    if not np.isfinite(forecast).all():
        raise ValueError(f"Nonfinite forecast in {path} at {p.origins[w]}")
    return forecast


def record_week(method, origin, group, truth, err):
    count, den = truth
    return dict(method=method, week=origin, group=group, rows=count, actual=den,
                err=float(err.sum(dtype=np.float64)))


def audit_dataset(args, dataset, *, candidate_runs=None):
    from ahss.panel import Panel

    base = args.runs/dataset
    candidates_dir = (candidate_runs/dataset if candidate_runs is not None else base)/"candidates"
    p = Panel(args.panels/f"{dataset}.npz", quick=args.quick)
    test = np.flatnonzero(p.split == "test")
    if not len(test):
        raise ValueError(f"No test origins for {dataset}")
    calendar = p.origins[test].astype("datetime64[D]")
    first, last = map(np.datetime64, TEST_DATES[dataset])
    count_full = int(p.eligible[test].sum())*len(DAYS)
    canonical = (count_full == EXPECTED[dataset]
                 and np.array_equal(calendar, np.arange(first, last+1, 7)))
    if not args.quick and not canonical:
        raise ValueError(f"{dataset} has {count_full} rows at {calendar[0]} to {calendar[-1]} "
                         f"and differs from the formal test calendar and coverage")
    eligible = p.eligible
    if args.sample == "common84":
        from run import common_history
        eligible = common_history(p)
    sources = {}
    weeks = {method: [] for method in args.methods}
    shared_comparison = set(SHARED_GATE).intersection(args.methods)
    for w in test:
        origin = str(p.origins[w])
        filename = f"{origin}.npz"
        main_rows = np.flatnonzero(p.eligible[w])
        with np.load(candidates_dir/filename) as candidates:
            if not np.array_equal(candidates["rows"], main_rows):
                raise ValueError(f"Candidate keys differ in {dataset}/{origin}")
            own_info, other_info = candidates["fullown_x"], candidates["fullother_x"]
        include = eligible[w, main_rows]
        rows = main_rows[include]
        y = p.window(w, rows, "y", DAYS)
        if not np.isfinite(y).all() or (y < 0).any():
            raise ValueError(f"Panel actuals invalid in {dataset}/{origin}")
        own, other = own_info[include, 1], other_info[include, 1]
        masks = dict(zip(GROUPS, [np.ones(len(rows), bool), (own < 2) & (other >= 2),
                                  (own < 2) & (other < 2), own >= 2]))
        if shared_comparison:
            both = (own_info[include, 0] > 0) & (other_info[include, 0] > 0)
            masks[PAIRED_TARGET] = masks[GROUPS[1]] & both
        for minimum in args.thresholds:
            label = f"目标组（匹配周阈值 {minimum}）"
            masks[label] = (own < minimum) & (other >= minimum)
        truth = {group: (int(mask.sum())*len(DAYS), float(y[mask].sum(dtype=np.float64)))
                 for group, mask in masks.items()}
        for method in args.methods:
            if method == "nopeer" and dataset != "rohlik":
                continue
            if method in args.parquet:
                template, column = args.parquet[method]
                path = Path(template.format(dataset=dataset, origin=origin))
                forecast = parquet_forecast(path, column, p, w, rows, y, "{origin}" in template)
                sources[method] = f"Parquet {template} · {column}"
            else:
                directory = args.method_path.get(method, method)
                path = base/directory/filename
                with np.load(path) as pred:
                    forecast = validate_forecast(pred, p, w, rows)
                    if "actual" in pred:
                        actual = pred["actual"]
                        if actual.shape != y.shape or not np.allclose(actual, y, rtol=1e-7, atol=1e-6):
                            raise ValueError(f"Actuals differ in {path}")
                sources[method] = f"逐周 NPZ {directory}/"
            err = abs(forecast-y)
            weeks[method].extend(record_week(method, origin, group, truth[group], err[mask])
                                 for group, mask in masks.items()
                                 if method not in SHARED_GATE or group in (PAIRED_TARGET, GROUPS[0]))
    scores = {}
    for method in sources:
        weekly = weeks[method]
        scores[method] = {
            "source": sources[method],
            "metrics": {group: summary_metrics([r for r in weekly if r["group"] == group])
                        for group in dict.fromkeys(r["group"] for r in weekly)},
            "weekly": weekly,
        }
    if not scores or not any(score["metrics"][GROUPS[0]]["rows"] for score in scores.values()):
        raise ValueError(f"No forecasts with test rows in {dataset}")
    return {"test_origins": calendar.astype(str).tolist(), "formal_panel": canonical, "methods": scores}


def source_grid(checks):
    lines = ["## 现有汇总的口径核对", "",
             "| 数据集 | 完整方法反推均值 | 固定来源反推均值 | 所有方法的舍入区间有公共交集 |",
             "|---|---:|---:|---|"]
    for dataset, check in checks.items():
        means = check["inferred_means"]
        values = [number((means.get(m) or {}).get("point")) for m in ("dynamic", "fixed")]
        match = "有" if check["common_mean_possible"] else "无"
        lines.append(f"| {dataset} | {values[0]} | {values[1]} | {match} |")
    return lines + [
        "",
        "同一批日行按代码定义汇总时，100 × MAE ÷ WAPE (%) 应等于实际销量均值。"
        "只有舍入区间有公共交集才可能由同一组日行产生。逐行评测用于定位口径差异。",
        "",
    ]


def compare_summary(metrics, reported):
    if not reported or metrics["wape"] is None or metrics["mae"] is None:
        return "—"
    observed = [metrics["wape"], metrics["mae"]]
    matches = [abs(Decimal(str(value))-old) <= rounding_step(old)/2
               for value, old in zip(observed, reported)]
    return "一致" if all(matches) else f"差值 {observed[0]-float(reported[0]):+.6f} / {observed[1]-float(reported[1]):+.6f}"


def render(data, original):
    lines = ["# WAPE 和 MAE 核对", "",
             "WAPE (%) 为总绝对误差除以实际销量和再乘以 100，MAE 为同一总绝对误差除以日行数。",
             ""]
    if data["summary_checks"]:
        lines.extend(source_grid(data["summary_checks"]))
    if not data["datasets"]:
        return "\n".join(lines)
    datasets = data["datasets"]
    lines += ["## 已核对的预测结果", "", f"评估样本为 `{data['sample']}`。", ""]
    for dataset, result in datasets.items():
        methods = result["methods"]
        lines += [f"### {dataset}", "",
                  "| 方法 | 分组 | 日行数 | 实际销量和 | 绝对误差和 | WAPE (%) | MAE | 与原汇总 | 预测来源 |",
                  "|---|---|---:|---:|---:|---:|---:|---|---|"]
        for method, score in methods.items():
            for group, values in score["metrics"].items():
                if method in SHARED_GATE and group == GROUPS[0]:
                    continue
                reference = "—"
                if group == GROUPS[0] and data["sample"] == "full" and result["formal_panel"]:
                    reference = compare_summary(values, original.get(method, {}).get(dataset))
                values_fmt = [number(values[k]) for k in ("actual_sum", "abs_error_sum", "wape", "mae")]
                fields = [method_name(method), group, str(values["rows"]), *values_fmt, reference, score["source"]]
                lines.append("| " + " | ".join(fields) + " |")
        lines.append("")
        compare = [m for m in PAIR_METHODS if m in methods]
        if "dynamic" in methods and compare:
            lines += ["目标组的差值为完整方法减去对照的 WAPE，单位为百分点。", "",
                      "| 对照 | 分组 | 差值 | 95% 周块区间 | 日行数 | 有样本周数 |",
                      "|---|---|---:|---|---:|---:|"]
            for m in compare:
                target = PAIRED_TARGET if m in SHARED_GATE else GROUPS[1]
                main = [r for r in methods["dynamic"]["weekly"] if r["group"] == target]
                reference = [r for r in methods[m]["weekly"] if r["group"] == target]
                ci = interval(main, reference)
                w_main = methods["dynamic"]["metrics"][target]["wape"]
                w_ref = methods[m]["metrics"][target]["wape"]
                delta = None if w_main is None or w_ref is None else w_main-w_ref
                ci_text = "—" if ci is None else "[" + ", ".join(number(x) for x in ci) + "]"
                lines.append(f"| {method_name(m)} | {target} | {number(delta)} | {ci_text} | "
                             f"{sum(r['rows'] for r in main)} | {sum(r['rows'] > 0 for r in main)} |")
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, default=ROOT/"data/clean")
    parser.add_argument("--runs", type=Path, default=ROOT/"data/source_runs/chronos",
                        help="root containing one forecast directory per dataset")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--methods", nargs="+", default=[])
    parser.add_argument("--source", type=Path, help="optional Markdown summary for explicit comparison")
    parser.add_argument("--source-only", action="store_true", help="check table arithmetic without daily files")
    parser.add_argument("--method-path", action="append", nargs=2, metavar=("METHOD", "DIRECTORY"), default=[],
                        help="weekly NPZ directory relative to the dataset run directory")
    parser.add_argument("--parquet", action="append", nargs=3, metavar=("METHOD", "PATH", "COLUMN"), default=[],
                        help="keyed long-format Parquet file or template using {dataset} and/or {origin}")
    parser.add_argument("--sample", choices=("full", "common84"), default="full")
    parser.add_argument("--thresholds", type=int, nargs="+", default=[])
    parser.add_argument("--quick", action="store_true", help="audit a quick-run panel and forecast directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.source_only and not args.methods:
        parser.error("--methods must list the forecasts to score")
    if args.source_only and args.source is None:
        parser.error("--source-only requires --source")
    args.method_path = dict(args.method_path)
    args.parquet = {method: (path, column) for method, path, column in args.parquet}
    mentioned = set(args.method_path) | set(args.parquet)
    if mentioned - set(args.methods) or set(args.parquet) & set(args.method_path):
        parser.error("Explicit forecast sources must refer to methods named in --methods and be unique")
    if len(set(args.methods)) != len(args.methods) or any(i < 1 for i in args.thresholds):
        parser.error("Method IDs must be unique and thresholds must be positive")
    original = read_summary(args.source)
    if args.source_only and not original:
        parser.error("Source table does not exist")
    data = {
        "sample": args.sample, "source": str(args.source) if args.source else None,
        "summary_checks": check_summary(original, args.datasets), "datasets": {},
    }
    try:
        if not args.source_only:
            for dataset in args.datasets:
                data["datasets"][dataset] = audit_dataset(args, dataset)
                print(f"{dataset} audit complete", flush=True)
    except (OSError, ValueError, KeyError) as error:
        print(f"Forecast audit failed: {error}", file=sys.stderr)
        return 1
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"指标核对.md").write_text(render(data, original)+"\n")
    (args.output/"audit.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(f"Audit written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
