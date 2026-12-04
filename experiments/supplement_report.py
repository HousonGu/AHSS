"""Report the shared-gate, rare-activity, and alternate-backbone experiments."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from audit_metrics import audit_dataset
from report import DATASETS, EXPECTED, GROUPS, PAIRED_TARGET, SHARED_GATE, TEST_DATES, interval, number
from ahss.experiments import ALTERNATE_BACKBONES, PATCH_SPARSE_BACKBONES, PATCH_SPARSE_SEEDS

ROOT = Path(__file__).resolve().parents[1]
ALL, RARE = GROUPS[:2]
DATASET_LABELS = dict(zip(DATASETS, ("Favorita", "M5", "Rossmann", "Rohlik")))
METHOD_LABELS = {"fixed": "Global fixed source", "direct": "Direct adjustment",
                 "backbone": "Bare backbone", "dynamic": "AHSS",
                 "fixed_own_shared_gate": "Own-series first (shared gate)",
                 "fixed_other_shared_gate": "Peer first (shared gate)"}
BACKBONE_LABELS = {"chronos": "Chronos-2", "lightgbm": "LightGBM", "tirex2": "TiRex-2",
                   "patchtst": "PatchTST", "sparsetsf": "SparseTSF"}


def audit(args, dataset, runs, methods, candidates=None):
    options = SimpleNamespace(runs=runs, panels=args.panels, quick=args.quick, sample="full",
                              methods=methods, thresholds=[], parquet={}, method_path={})
    return audit_dataset(options, dataset, candidate_runs=candidates)


def calendar(dataset):
    first, last = (np.datetime64(d, "D") for d in TEST_DATES[dataset])
    return np.arange(first, last + 1, 7).astype(str).tolist()


def weeks_for(records, method, group, dates):
    rows = sorted((r for r in records if r["method"] == method and r["group"] == group),
                  key=lambda r: r["week"])
    if [r["week"] for r in rows] != dates:
        raise ValueError(f"Incomplete or duplicated weekly records for {method}/{group}")
    for row in rows:
        if (row["rows"] < 0 or row["rows"] % 7 or not np.isfinite([row["actual"], row["err"]]).all()
                or min(row["actual"], row["err"]) < 0
                or (row["rows"] == 0 and (row["actual"] or row["err"]))):
            raise ValueError(f"Invalid pooled errors for {method}/{group}/{row['week']}")
    return rows


def paired(records, method, group, dates):
    dynamic = weeks_for(records, "dynamic", group, dates)
    ref = weeks_for(records, method, group, dates)
    ci = interval(dynamic, ref)
    den = sum(row["actual"] for row in dynamic)
    result = {"days": sum(row["rows"] for row in dynamic),
              "weeks": sum(row["rows"] > 0 for row in dynamic), "interval": ci}
    result["delta"] = (100 * sum(a["err"] - b["err"] for a, b in zip(dynamic, ref)) / den
                       if den else None)
    return result


def flatten_audit(result):
    return [record for score in result["methods"].values() for record in score["weekly"]]


def rare_records(args, dataset):
    directory = args.runs / dataset
    dates = calendar(dataset)
    sources = [directory / "result.json"]
    if args.weekly_audit:
        sources.insert(0, args.weekly_audit)
    if not args.quick:
        for path in sources:
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as error:
                print(f"{dataset}: {path}: {error}. Checking remaining inputs.", flush=True)
                continue
            if "datasets" in data:
                if data.get("sample") != "full" or data.get("thresholds"):
                    continue
                entry = data["datasets"].get(dataset, {})
                if not entry.get("formal_panel") or entry["test_origins"] != dates:
                    continue
                records = flatten_audit(entry)
            else:
                if data.get("dataset") != dataset or not data.get("formal"):
                    continue
                records = data["weekly"]
            try:
                for method in ("dynamic", "fixed"):
                    overall = weeks_for(records, method, ALL, dates)
                    if sum(row["rows"] for row in overall) != EXPECTED[dataset]:
                        raise ValueError("Formal test coverage differs")
                paired(records, "fixed", RARE, dates)
            except ValueError as error:
                print(f"{dataset}: {path}: {error}. Checking weekly forecasts.", flush=True)
                continue
            return records, dates, str(path)
    methods = ["dynamic", "fixed"]
    if not args.quick and all((directory / "direct" / f"{d}.npz").is_file() for d in dates):
        methods.append("direct")
    audited = audit(args, dataset, args.runs, methods)
    return flatten_audit(audited), audited["test_origins"], str(directory / "*" / "YYYY-MM-DD.npz")


def interval_text(ci):
    return "—" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def signed(value):
    return "—" if value is None else f"{value:+.3f}"


def rare_report(args, lines):
    lines += ["| 数据集 | 对照 | AHSS − 对照 WAPE (pp) | 95% 周块区间 | 目标日行 | 有样本周数 |",
              "|---|---|---:|---:|---:|---:|"]
    sources = []
    for dataset in args.datasets:
        records, dates, source = rare_records(args, dataset)
        sources.append(f"- {DATASET_LABELS[dataset]} `{source}`")
        results = {"fixed": paired(records, "fixed", RARE, dates)}
        if any(row["method"] == "direct" and row["group"] == RARE for row in records):
            try:
                results["direct"] = paired(records, "direct", RARE, dates)
            except ValueError as error:
                print(f"{dataset}: optional direct-adjustment comparison omitted: {error}", flush=True)
        for method, result in results.items():
            lines.append(f"| {DATASET_LABELS[dataset]} | {METHOD_LABELS[method]} | {signed(result['delta'])} | "
                         f"{interval_text(result['interval'])} | {result['days']} | {result['weeks']} |")
    lines += ["", "### 预测来源", "", *sources]


def average_weekly_errors(results):
    """Pool each matched week's errors across seeds without averaging predictions."""
    weekly = [flatten_audit(result) for result in results]
    if len(weekly) == 1:
        return weekly[0]
    columns = ("method", "group", "week", "rows", "actual")
    averaged = []
    for rows in zip(*weekly, strict=True):
        first = rows[0]
        if any(row[key] != first[key] for row in rows[1:] for key in columns):
            raise ValueError("Weekly test support differs between backbone seeds")
        averaged.append(dict(first, err=sum(row["err"] for row in rows) / len(rows)))
    return averaged


def metric_cell(results, method):
    metrics = [result["methods"][method]["metrics"][ALL] for result in results]
    formatted = []
    for key in ("wape", "mae"):
        values = [metric[key] for metric in metrics]
        if any(value is None for value in values):
            formatted.append("—")
            continue
        mean = number(float(np.mean(values)))
        formatted.append(f"{mean} ± {number(float(np.std(values, ddof=1)))}" if len(values) > 1 else mean)
    return " / ".join(formatted)


def score_report(args, lines):
    shared = args.mode == "shared"
    if not shared and set(args.backbones).intersection(PATCH_SPARSE_BACKBONES):
        lines += ["PatchTST 和 SparseTSF 的 WAPE 与 MAE 报告三个种子的均值 ± 样本标准差。"
                  "配对差值使用三个种子的平均周误差，区间在这三个种子上对相同日期块重采样。"
                  "其余骨干各报告一次运行。", ""]
    count_column = "" if shared else " 运行数 |"
    count_alignment = "" if shared else "---:|"
    lines += [f"| 骨干 | 数据集 |{count_column} 对照 | AHSS WAPE / MAE | 对照 WAPE / MAE | 全测试 ΔWAPE (pp) | "
              "目标组 ΔWAPE (pp) | 95% 周块区间 | 目标日行 | 有样本周数 |",
              f"|---|---|{count_alignment}---|---:|---:|---:|---:|---:|---:|---:|"]
    for backbone in ("chronos",) if shared else args.backbones:
        methods = SHARED_GATE if shared else ("backbone",)
        for dataset in args.datasets:
            if shared:
                directories = [args.runs]
            elif backbone in PATCH_SPARSE_BACKBONES:
                directories = [args.seed_runs / str(seed) / backbone for seed in PATCH_SPARSE_SEEDS]
            else:
                directories = [args.cross_runs / backbone]
            results = [audit(args, dataset, path, ["dynamic", *methods], args.runs) for path in directories]
            records = average_weekly_errors(results)
            dates = results[0]["test_origins"]
            dynamic = metric_cell(results, "dynamic")
            count = "" if shared else f" {len(results)} |"
            for method in methods:
                comparison = metric_cell(results, method)
                overall = paired(records, method, ALL, dates)
                target = paired(records, method, PAIRED_TARGET if shared else RARE, dates)
                lines.append(f"| {BACKBONE_LABELS[backbone]} | {DATASET_LABELS[dataset]} |{count} "
                             f"{METHOD_LABELS[method]} | {dynamic} | {comparison} | "
                             f"{signed(overall['delta'])} | {signed(target['delta'])} | "
                             f"{interval_text(target['interval'])} | {target['days']} | {target['weeks']} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("shared", "rare", "cross"))
    parser.add_argument("--panels", type=Path, default=ROOT / "data/clean")
    parser.add_argument("--runs", type=Path, required=True, help="existing Chronos-2 run directory")
    parser.add_argument("--cross-runs", type=Path)
    parser.add_argument("--seed-runs", type=Path, help="root with SEED/BACKBONE/DATASET run directories")
    parser.add_argument("--backbones", nargs="+", choices=ALTERNATE_BACKBONES, default=ALTERNATE_BACKBONES)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--weekly-audit", type=Path, help="optional archived audit_metrics.py audit.json")
    parser.add_argument("--output", type=Path, required=True, help="Markdown result file")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.datasets = args.datasets or (["favorita", "rohlik"] if args.mode == "rare" else DATASETS)
    if args.mode == "cross":
        seeded = set(args.backbones).intersection(PATCH_SPARSE_BACKBONES)
        if seeded and not args.seed_runs:
            parser.error("PatchTST/SparseTSF reports require --seed-runs")
        if set(args.backbones) - seeded and not args.cross_runs:
            parser.error("LightGBM/TiRex-2 reports require --cross-runs")
    heading, purpose, expectation = {
        "shared": ("共享门控消融", "固定完整方法的融合模型与开发期误差历史，衡量替换来源规则的影响。",
                   "两类参考都可用的目标查询最直接检验动态来源规则。全测试集用于衡量实际覆盖下的收益。"),
        "rare": ("罕见活动目标组配对结果", "评估自身匹配周少于 2 且同组匹配周至少 2 的查询。",
                 "完整方法相对开发期选定的全局固定来源，出现负的配对 WAPE 差值。"),
        "cross": ("跨骨干验证", "在相同测试日行上评估各骨干接入 AHSS 前后的误差。",
                  "在多个骨干上观察到负的配对 WAPE 差值，并报告变化幅度与数据集差异。"),
    }[args.mode]
    lines = [f"# {heading}", "", "## 任务的意义", "", purpose, "", "## 结果期望", "", expectation,
             "", "## 实际结果", ""]
    if args.quick:
        lines += ["小面板试跑结果，仅用于验证流程。", ""]
    lines += ["差值为 AHSS 的 WAPE 减去对照的 WAPE。以完整测试日历按四周循环块重采样，"
              "包含目标组为空的周。表中的周数只计有目标日行的周。", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "rare":
        rare_report(args, lines)
    else:
        score_report(args, lines)
    args.output.write_text("\n".join(lines) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
