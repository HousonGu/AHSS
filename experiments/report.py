"""Summarize paired predictions and clearly attributed published results."""
import argparse
import json
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ahss.experiments import NAMES
from ahss.balance import GRID

DATASETS = ["favorita","m5","rossmann","rohlik"]
EXPECTED = dict(zip(DATASETS,[311850,11053322,196630,283185]))
TEST_DATES = {
    "favorita": ("2017-02-20", "2017-08-07"),
    "m5": ("2015-05-25", "2016-05-16"),
    "rossmann": ("2015-01-26", "2015-07-20"),
    "rohlik": ("2023-12-04", "2024-05-27"),
}
PUBLISHED = {
    "ETS":[17.72,85.4,75.47,.992,25.07,1477,27,37.1],
    "SARIMA":[15.94,76.8,77.85,1.023,23.22,1368,26.39,36.3],
    "Ridge":[18.58,89.6,74.99,.986,18.52,1091,25.80,35.4],
    "XGBoost":[15.63,75.4,73.30,.964,15.91,937,20.92,28.7],
    "LightGBM residual":[15.15,73,66.54,.875,17.94,1057,20.10,27.6],
    "TimeFuse":[14.25,68.7,67.48,.887,18.74,1104,19.87,27.3],
    "PFRP":[17.03,82.1,73.44,.965,21.23,1251,22.88,31.4],
    "PIR":[15.58,75.1,72.96,.959,20.53,1210,20.23,27.8],
    "SARAF":[21.60,104.1,73.94,.972,19.72,1162,25.64,35.2],
    "RAF":[14.80,71.4,68.70,.903,20.88,1230,20.58,28.3],
    "TFT (IJF 2021)":[13.91,67.1,64.83,.852,14.57,859,18.48,25.4],
    "文献 [1] 的检索融合对照":[13.28,64,64.12,.843,15.70,925,18.54,25.5]}
GROUPS = ["全部","自身少见、同组有先例","两类均少见","自身先例较多"]
PAIRED_TARGET = "目标组（双方候选可用）"
SHARED_GATE = ("fixed_own_shared_gate", "fixed_other_shared_gate")
SOURCE_DECISIONS = (
    "dynamic", "fixed", "fixed_own", "fixed_other", "equal_linear", "equal_local",
    "balanced_linear", "nopeer", "k1", "k2", "k8", "k16", "lambda_alt",
    "gamma_alt", "lambda_zero", "lambda_one", "gamma_zero", "gamma_one", *SHARED_GATE,
)
DISPLAY_NAMES = {
    "ridge": "Ridge", "pfrp": "PFRP", "pir": "PIR", "saraf": "SARAF", "raf": "RAF", "tft": "TFT",
    "ts_rag": "TS-RAG", "align_rag": "Align-RAG", "tirex2": "TiRex-2", "raft": "RAFT",
}


def method_name(key):
    return NAMES.get(key, DISPLAY_NAMES.get(key, key))


def validate_forecast(pred, p, w, rows):
    """Validate row IDs as well as explicit daily forecast keys."""
    expected = {
        "rows": rows,
        "series_id": p.series_id[rows].astype(str),
        "origin": p.origins[w],
        "target_dates": p.dates[p.pos[w] + np.arange(7)],
    }
    for name, values in expected.items():
        if name not in pred:
            raise ValueError(f"Missing {name} for {p.origins[w]}")
        actual = pred[name]
        if name in ("origin", "target_dates"):
            actual = np.asarray(actual).astype("datetime64[ns]")
        elif name == "series_id":
            actual = np.asarray(actual).astype(str)
        if not np.array_equal(actual, values):
            raise ValueError(f"Forecast {name} differs for {p.origins[w]}")
    forecast = np.asarray(pred["forecast"], dtype=np.float64)
    if forecast.shape != (len(rows), 7) or not np.isfinite(forecast).all():
        raise ValueError(f"Invalid daily forecast for {p.origins[w]}")
    return forecast


def summary_metrics(records):
    count = sum(r["rows"] for r in records)
    den = sum(r["actual"] for r in records)
    err = sum(r["err"] for r in records)
    return {
        "rows": count, "actual_sum": den, "abs_error_sum": err,
        "wape": 100 * err / den if den else None, "mae": err / count if count else None,
        "mean_actual": den / count if count else None,
    }


def evaluate(p,folder,test,methods,timing,formal):
    records = []
    imported_weeks = 0
    compute = np.zeros(2)
    for w in np.flatnonzero(np.isin(p.split,["dev","test"])):
        with np.load(folder/"candidates"/f"{p.origins[w]}.npz") as d:
            compute += d["seconds"]
    for w in test:
        name = f"{p.origins[w]}.npz"
        with np.load(folder/"candidates"/name) as cache:
            d = dict(cache)
        rows = d["rows"]
        y = p.window(w,rows,"y",np.arange(7))
        if not np.array_equal(rows,np.flatnonzero(p.eligible[w])) or not np.isfinite(y).all():
            raise ValueError("Incomplete test keys or truth")
        own,other = d["fullown_x"][:,1],d["fullother_x"][:,1]
        masks = [np.ones(len(y),bool),(own<2)&(other>=2),(own<2)&(other<2),own>=2]
        groups = dict(zip(GROUPS, masks))
        if set(SHARED_GATE).intersection(methods):
            groups[PAIRED_TARGET] = masks[1] & (d["fullown_x"][:,0]>0) & (d["fullother_x"][:,0]>0)
        for m in methods:
            with np.load(folder/m/name) as pred:
                errors = abs(validate_forecast(pred, p, w, rows)-y)
                if m=="factor_ref":
                    imported_weeks += int(pred["imported"])
                source_stats = m in SOURCE_DECISIONS
                if source_stats:
                    picked = pred["picked"]
                    tag = str(pred["tag"])
            pool = d
            if source_stats and tag+"own" not in pool:
                with np.load(folder/"candidates_extra"/name) as extra:
                    pool = {**d, **{k: extra[k] for k in extra.files if k.startswith(tag)}}
            if source_stats:
                delta = abs(pool[tag+"own"]-y).mean(1) - abs(pool[tag+"other"]-y).mean(1)
            for group,mask in groups.items():
                diagnostics = dict(pairs=0, ties=0, wins=0, regret=0.)
                if source_stats:
                    both = mask & (pool[tag+"own_x"][:,0]>0) & (pool[tag+"other_x"][:,0]>0)
                    decisive = both & (delta!=0)
                    correct = picked==(delta>0)
                    diagnostics = dict(pairs=int(both.sum()), ties=int((both & ~decisive).sum()),
                                       wins=int((decisive & correct).sum()),
                                       regret=float(abs(delta[both & ~correct]).sum()))
                records.append(dict(week=str(p.origins[w]),method=m,group=group,rows=int(mask.sum()*7),
                    actual=float(y[mask].sum(dtype=np.float64)),
                    err=float(errors[mask].sum(dtype=np.float64)), **diagnostics))
    penalties = None
    if "dynamic" in methods:
        with np.load(folder/"dynamic"/f"{p.origins[test[0]]}.npz") as f:
            penalties = GRID[int(str(f["tag"])[-1])]
    result=dict(penalties=penalties,dataset=p.dataset,formal=formal,imported_weeks=imported_weeks,weekly=records,
                shared_seconds=compute.tolist(),method_seconds=timing)
    path=folder/"result.json"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(path)
    write_report([result],folder/"结果.md")


def number(v):
    return "—" if v is None else f"{v:.3f}"


def interval(rows,ref):
    n=len(rows)
    if n<2:
        return None
    if [(r["week"], r["rows"], r["actual"]) for r in rows] != [
        (r["week"], r["rows"], r["actual"]) for r in ref
    ]:
        raise ValueError("Paired weeks and truth differ")
    if sum(r["rows"] > 0 for r in rows) < 2:
        return None
    rng=np.random.default_rng(42)
    k=min(4,n)
    starts=rng.integers(0,n,(1000,(n+k-1)//k))
    idx=((starts[:,:,None]+np.arange(k))%n).reshape(1000,-1)[:,:n]
    den=np.array([r["actual"] for r in rows])[idx].sum(1)
    diff=np.array([r["err"]-v["err"] for r,v in zip(rows,ref)])[idx].sum(1)
    if not (den>0).any():
        return None
    return np.percentile(100*diff[den>0]/den[den>0],[2.5,97.5])


def write_report(results,path):
    lines=["# 历史来源选择实验","", "## 任务的意义","","检验目标周自身先例稀少时，其他序列的历史能否改善七天销量预测。",
           "","## 结果期望","",
           "本文方法为「完整方法」，即 dynamic 分支：按目标序列当周的先例情况，在自身历史与同组其他序列的历史之间动态选择来源，"
           "再由两级门控融合成七天预测；κ 取 4，λ 与 γ 由验证期选出。"
           "它应在目标组（自身少见、同组有先例）上取得最低误差，同时提高较准来源的选中率；"
           "消融应显示增益主要来自动态选择而非融合方式，敏感性应显示结论对 κ、λ、γ 不敏感。",
           "","## 实际结果",""]
    for res in results:
        ds=res["dataset"]
        entries=res["weekly"]
        lines += [f"### {ds}","","| 来源 | 方法 | 分组 | 日行数 | WAPE (%) | MAE |","|---|---|---|---:|---:|---:|"]
        n=sum(r["rows"] for r in entries if r["method"]=="dynamic" and r["group"]=="全部")
        first,last=TEST_DATES[ds]
        weeks=sorted({r["week"] for r in entries})
        comparable = (res["formal"] and n==EXPECTED[ds]
                      and weeks == list(np.arange(np.datetime64(first), np.datetime64(last)+1, 7).astype(str)))
        del lines[-2:]
        lines += ["#### 对比实验",""]
        conventional = list(PUBLISHED)[:5]
        venues = {"TimeFuse":"ICML 2025","PFRP":"AAAI 2026","PIR":"NeurIPS 2025",
                  "SARAF":"KDD 2026","RAF":"AISTATS 2026"}
        header = ["| 数值来源 | 方法 | 分组 | 日行数 | WAPE (%) | MAE |","|---|---|---|---:|---:|---:|"]
        for title, keys in (("常规方法",conventional),("顶会与领域期刊方法",[*venues,"TFT (IJF 2021)"])):
            lines += [f"**{title}**",""]
            if comparable:
                lines += header
                i = 2*DATASETS.index(ds)
                for m in keys:
                    row = PUBLISHED[m]
                    citation = "表 4" if m.startswith("TFT") else "表 2"
                    lines.append(f"| 文献 [1] {citation} | {m} {venues.get(m,'')} | 全部 | {n} | {row[i]} | {row[i+1]} |")
                lines.append("")
            else:
                lines += ["当前为流程验证或测试覆盖未对齐，正式文献数值不并表。",""]
        for title,methods in (("同协议比较",["dynamic","backbone","direct","fixed","factor_ref"]),
                ("本次重跑的对照方法",["seasonal_naive","ets","sarima","ridge","xgboost","lightgbm",
                                      "lightgbm_resid","timefuse","pfrp","pir","saraf","raf","tft",
                                      "ts_rag","align_rag","tirex2","raft"]),
                ("消融实验",["equal_linear","equal_local","balanced_linear","dynamic","nopeer",
                             "backbone","shape_only","activity_only","fixed_own","fixed_other","pooled",
                             "constant_fusion",*SHARED_GATE]),
                ("敏感性试验",["k1","k2","dynamic","k8","k16","lambda_alt","lambda_zero","lambda_one",
                              "gamma_alt","gamma_zero","gamma_one"])):
            lines += [f"#### {title}","",*header]
            if comparable and title=="同协议比较":
                i=2*DATASETS.index(ds)
                row=PUBLISHED[NAMES["factor_ref"]]
                lines.append(f"| 文献 [1] 表 2 | {NAMES['factor_ref']} | 全部 | {n} | {row[i]} | {row[i+1]} |")
            for m in methods:
                if m not in res["method_seconds"]:
                    continue
                name = "κ = 4（完整方法，本文）" if title=="敏感性试验" and m=="dynamic" else method_name(m)
                if m in ("lambda_alt","gamma_alt") and res["penalties"] is not None:
                    j = int(m=="gamma_alt")
                    changed = 0.4 if res["penalties"][j]==0.1 else 0.1
                    name += f" = {changed}"
                for g in ((PAIRED_TARGET,) if m in SHARED_GATE else GROUPS):
                    rr=[r for r in entries if r["method"]==m and r["group"]==g]
                    totals = summary_metrics(rr)
                    label="本次运行"
                    if m=="factor_ref" and res["imported_weeks"]:
                        label=f"含 {res['imported_weeks']} 周导入预测"
                    lines.append(f"| {label} | {name} | {g} | {totals['rows']} | {number(totals['wape'])} | {number(totals['mae'])} |")
            lines.append("")
        lines += [f"测试期案例平衡参数 λ、γ 为 {res['penalties']}。","",
                  "| 来源选择策略 | 双方可用的序列周 | 平局 | 非平局选对率 (%) | 相对事后较优来源多付的 MAE |",
                  "|---|---:|---:|---:|---:|"]
        for m in ("fixed","equal_linear","equal_local","balanced_linear","dynamic","nopeer","k1","k16"):
            rr=[r for r in entries if r["method"]==m and r["group"]=="全部"]
            if rr:
                pairs,ties,wins,regret=[sum(r[k] for r in rr) for k in ("pairs","ties","wins","regret")]
                lines.append(f"| {NAMES[m]} | {pairs} | {ties} | {number(100*wins/(pairs-ties) if pairs>ties else None)} | {number(regret/pairs if pairs else None)} |")
        lines += ["","目标组动态选择减去各对照的 WAPE 差值（百分点，按相邻周循环块重采样，95% 区间）：",""]
        for m in ("fixed","direct","factor_ref","backbone","fixed_own","fixed_other","pooled",
                  "lightgbm_resid","ts_rag","align_rag","tirex2","raft",*SHARED_GATE):
            group = PAIRED_TARGET if m in SHARED_GATE else GROUPS[1]
            rr=[r for r in entries if r["method"]=="dynamic" and r["group"]==group]
            ref=[r for r in entries if r["method"]==m and r["group"]==group]
            if not ref or not rr:
                continue
            ci=interval(rr,ref)
            den=sum(r["actual"] for r in rr)
            point=sum(r["err"]-v["err"] for r,v in zip(rr,ref))
            lines.append(f"- {method_name(m)}在{group}为 {number(100*point/den if den else None)}，区间 {ci.round(3).tolist() if ci is not None else '—'}，有样本周数 {sum(r['rows']>0 for r in rr)}。")
        lines += ["",f"骨干与共同候选生成用时分别为 {res['shared_seconds'][0]:.1f} 和 {res['shared_seconds'][1]:.1f} 秒。各分支拟合、预测及读写用时（秒）："+
                  "，".join(f"{method_name(m)} {s:.1f}" for m,s in res["method_seconds"].items())+"。",""]
    lines += ["[1] Gu 等，2026。引用数值见[四个零售数据集的统一评测，表 2 与表 4](https://arxiv.org/html/2610.40160v1)。"]
    path.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("datasets",nargs="+",choices=DATASETS)
    args=parser.parse_args()
    write_report([json.loads((args.folder/d/"result.json").read_text()) for d in args.datasets],args.folder/"结果.md")
