"""Shared experiment definitions and chronological balance-penalty selection."""
import numpy as np
from .balance import GRID

NAMES = {
    "dynamic":"完整方法（本文）", "equal_linear":"等权＋全局", "equal_local":"等权＋全局和局部",
    "balanced_linear":"优化加权＋全局", "fixed":"固定来源", "direct":"环境因素直接修正",
    "factor_ref":"文献 [1] 的检索融合对照", "nopeer":"去同类促销比例",
    "ets":"ETS", "sarima":"SARIMA", "xgboost":"XGBoost", "lightgbm":"LightGBM",
    "lightgbm_resid":"LightGBM residual", "timefuse":"TimeFuse",
    "k1":"κ = 1", "k16":"κ = 16",
    "lambda_alt":"变更案例距离惩罚 λ", "gamma_alt":"变更权重集中惩罚 γ",
    "backbone": "Chronos-2（原已知协变量）", "seasonal_naive": "Seasonal Naive",
    "fixed_own": "活动参考优先用本序列", "fixed_other": "活动参考优先用同组",
    "fixed_own_shared_gate": "优先本序列（共用完整方法融合）",
    "fixed_other_shared_gate": "优先同组（共用完整方法融合）",
    "pooled": "活动案例混池取 Top-K", "shape_only": "骨干＋形态参考",
    "activity_only": "骨干＋活动参考", "constant_fusion": "两级融合使用固定权重",
    "k2": "κ = 2", "k8": "κ = 8",
    "lambda_zero": "λ = 0", "lambda_one": "λ = 1",
    "gamma_zero": "γ = 0", "gamma_one": "γ = 1",
}
EXTRA_PENALTIES = {"lambda_zero": (0, 0.), "lambda_one": (0, 1.),
                   "gamma_zero": (1, 0.), "gamma_one": (1, 1.)}
LOCAL = dict.fromkeys(("dynamic", "equal_local", "nopeer", "lambda_alt", "gamma_alt",
                       "activity_only", "constant_fusion", *EXTRA_PENALTIES), 4)
LOCAL.update(k1=1, k2=2, k8=8, k16=16)
CACHE_ONLY = ("backbone",)
PATCH_SPARSE_BACKBONES = ("patchtst", "sparsetsf")
PATCH_SPARSE_SEEDS = (20261005, 20261006, 20261007)
ALTERNATE_BACKBONES = ("lightgbm", "tirex2", *PATCH_SPARSE_BACKBONES)
SHARED_GATE = {"fixed_own_shared_gate": "fixed_own", "fixed_other_shared_gate": "fixed_other"}
SUPPLEMENT = (*CACHE_ONLY, "fixed_own", "fixed_other", "pooled",
              "shape_only", "activity_only", "constant_fusion", *SHARED_GATE,
              "k2", "k8", *EXTRA_PENALTIES)


def extra_penalties(methods, choice):
    result = {}
    for method in EXTRA_PENALTIES.keys() & set(methods):
        index, value = EXTRA_PENALTIES[method]
        pair = list(GRID[choice["full"]])
        pair[index] = value
        result[method] = tuple(pair)
    return result


def candidate_tag(method, choice):
    if method in EXTRA_PENALTIES:
        return method
    if method in CACHE_ONLY or method == "shape_only":
        return "full"
    if method in ("equal_linear","equal_local","direct","factor_ref"):
        return "full"
    prefix = "nopeer" if method=="nopeer" else "full"
    index = choice[prefix]
    lam,gamma = GRID[index]
    if method=="lambda_alt":
        index = GRID.index((0.4 if lam==0.1 else 0.1,gamma))
    elif method=="gamma_alt":
        index = GRID.index((lam,0.4 if gamma==0.1 else 0.1))
    return prefix + str(index)


def choose_grid(panel, dev, test, weekly):
    prefixes = ["full","nopeer"] if panel.dataset=="rohlik" else ["full"]
    loss = {p: np.zeros(len(GRID)) for p in prefixes}
    choices = {}
    warmup = set(dev[:max(len(dev)//2,1)])
    for w in np.r_[dev,test]:
        choices[w] = {p:int(np.argmin(loss[p])) for p in prefixes}
        if w not in warmup:
            continue
        with np.load(weekly/(str(panel.origins[w])+".npz")) as f:
            y = panel.window(w,f["rows"],"y",np.arange(7))
            scale = np.maximum(f["mean"],1)[:,None]
            for p in prefixes:
                for src in ("own","other"):
                    ok = f[p+src+"_x"][:,0] > 0
                    for j in range(len(GRID)):
                        loss[p][j] += np.nansum(np.abs(f[f"{p}{j}{src}"][ok]-y[ok])/scale[ok])
    return choices
