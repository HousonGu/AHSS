"""Retrieve own-series and peer candidates from completed historical weeks."""
import numpy as np
from scipy.stats import rankdata
from .balance import conditions, balanced
from .panel import peer_mean
from .retrieval import select

HISTORY = np.arange(-56, 0)
WEEK = np.arange(7)


def signature(promo, event):
    # Sorted seven joint states preserve multiplicity, irrespective of weekday.
    return np.sort(promo.astype(int) * 2 + event.astype(int), axis=1)


def peer_bin(promo, share, cuts):
    avg = peer_mean(promo, share)
    return np.where(~promo.any(1), -2, np.where(np.isfinite(avg), np.searchsorted(cuts, avg), -1))


def candidates(panel, w, queries, backbone, *, case_count=8, activity_lookback=56,
               shape_reference=None, penalties=None, include_pool=False):
    return candidate_budgets(
        panel, w, queries, backbone, (case_count,), activity_lookback=activity_lookback,
        shape_reference=shape_reference, penalties=penalties, include_pool=include_pool
    )[case_count]


def candidate_budgets(panel, w, queries, backbone, budgets, *, activity_lookback=56,
                      shape_reference=None, penalties=None, include_pool=False):
    """Use one ranked activity bank to produce each requested budget."""
    n = len(queries)
    base_history = panel.window(w, queries, "y", HISTORY)
    activity_history = np.arange(-activity_lookback, 0)
    history = base_history if activity_lookback == 56 else panel.window(w, queries, "y", activity_history)
    history_scale = np.maximum(history.mean(1), 1)
    scale = np.maximum(base_history.mean(1), 1)
    q1, q2 = [panel.window(w, queries, f"factor{i}", WEEK) for i in (1, 2)]
    if shape_reference is None:
        shape_reference = dict(shape=base_history[:, -7:].copy(), factor_ref=base_history[:, -7:].copy(),
                               factor_dist=np.zeros((n, 2)))
        compute_shape = True
    else:
        compute_shape = False
    out = dict(rows=queries, b=backbone, **shape_reference, bank=np.zeros(n), mean=base_history.mean(1),
               std=base_history.std(1), zero=(base_history == 0).mean(1), f1=q1, f2=q2)
    if panel.dataset == "favorita":
        out["promo"] = panel.window(w, queries, "promo_count", WEEK)
    peer = panel.dataset == "rohlik"
    variants = ["full", "nopeer"] if peer and penalties is None else ["full"]
    if peer:
        out["peer"] = panel.window(w, queries, "peer_share", WEEK)
    results = {budget: out.copy() for budget in budgets}
    max_budget = max(budgets)
    banks = {}
    for budget, result in results.items():
        for tag in variants:
            width = 28 if peer and tag=="full" else 14
            sources = ("own", "other", "pool") if include_pool and tag == "full" else ("own", "other")
            for src in sources:
                banks[budget,tag,src] = (
                    np.zeros((n,budget,width),dtype="float32"), np.zeros((n,budget)),
                    np.zeros((n,budget,7)), np.full((n,budget),-1))
                result[tag+src+"_equal"] = np.zeros((n,3))
                result[tag + src] = backbone.copy()
                # pool size, matched prior dates, mean shape/factor mismatch, peer distance, coverage
                result[tag + src + "_x"] = np.zeros((n, 7))
    legal = np.flatnonzero(panel.origins + np.timedelta64(6, "D") < panel.origins[w])
    query_index = np.full(len(panel.series_id), -1, dtype=np.intp)
    query_index[queries] = np.arange(len(queries))
    for group in panel.groups:
        qidx = query_index[group]
        qidx = qidx[qidx >= 0]
        if not len(qidx):
            continue
        # Use numerical ID order on Rossmann/Rohlik and lexical order elsewhere.
        if panel.dataset in ("favorita", "m5"):
            group = group[np.argsort(panel.series_id[group], kind="stable")]
        week_idx, member_idx = np.nonzero(panel.reference[np.ix_(legal, group)])
        if not len(week_idx):
            continue
        weeks, members = legal[week_idx], group[member_idx]
        starts = panel.pos[weeks, None]
        base_ph = panel.y[members[:, None], starts + HISTORY]
        norm = np.maximum(base_ph.mean(1), 1)[:, None]
        ph = base_ph if activity_lookback == 56 else panel.y[members[:, None], starts + activity_history]
        ph = ph / np.maximum(ph.mean(1, keepdims=True), 1)
        dates = starts + WEEK
        target = panel.y[members[:, None], dates] / norm
        a, b = panel.factor1[members[:, None], dates], panel.factor2[members[:, None], dates]
        sig = signature(a, b)
        if peer:
            peers = panel.peer_share[members[:, None], dates]
            bins = peer_bin(a, peers, panel.peer_cuts)
        for i in qidx:
            ds = ((ph - history[i] / history_scale[i]) ** 2).mean(1)
            d1, d2 = (a != q1[i]).mean(1), (b != q2[i]).mean(1)
            out["bank"][i] = len(members)
            if compute_shape and len(members) >= 8:
                choice, distance = select(ds[None], d1[None], d2[None])
                out["shape"][i] = target[choice["shape"][0]].mean(0) * scale[i]
                selected = choice["factor"][0]
                out["factor_ref"][i] = target[selected].mean(0) * scale[i]
                out["factor_dist"][i] = [distance[name][0, selected[k::2]].mean()
                                       for k, name in enumerate(("factor1_branch", "factor2_branch"))]
            score = sum(rankdata(d) / len(d) for d in (ds, d1, d2))
            match = (sig == signature(q1[i:i+1], q2[i:i+1])).all(1)
            if peer:
                delta = np.abs(peers - out["peer"][i])
                covered = np.isfinite(delta).sum(1)
                dp = np.nansum(delta, axis=1) / np.maximum(covered, 1)
                covered_mask = covered > 0
                env_score = score / 3
                if covered_mask.any():
                    rank = rankdata(dp[covered_mask]) / covered_mask.sum()
                    env_score[covered_mask] = (score[covered_mask] + rank) / 4
                query_bin = peer_bin(q1[i:i+1], out["peer"][i:i+1], panel.peer_cuts)[0]
            for tag in variants:
                use_peer = peer and tag == "full"
                order = np.argsort(env_score if use_peer else score, kind="stable")
                same = members[order] == queries[i]
                similar = match & (bins == query_bin) if use_peer else match
                subsets = [("own", order[same]), ("other", order[~same])]
                if include_pool and tag == "full":
                    subsets.append(("pool", order))
                for src, subset in subsets:
                    if not len(subset):
                        continue
                    ranked = subset[:max_budget]
                    historical = conditions(a[ranked], b[ranked], peers[ranked] if use_peer else None)
                    query = conditions(q1[i], q2[i], out["peer"][i] if use_peer else None)
                    mismatch = (historical-query)/panel.condition_scales[:len(query)]
                    rank_distance = (env_score if use_peer else score/3)[ranked]
                    sales = target[ranked] * scale[i]
                    match_weeks = len(np.unique(weeks[subset[similar[subset]]]))
                    for budget, result in results.items():
                        top = ranked[:budget]
                        diff, distance, trajectories, origins = banks[budget,tag,src]
                        k = len(top)
                        diff[i,:k] = mismatch[:k]
                        distance[i,:k] = rank_distance[:k]
                        trajectories[i,:k] = sales[:k]
                        origins[i,:k] = weeks[top]
                        result[tag + src][i] = sales[:k].mean(0)
                        result[tag + src + "_x"][i] = [
                            len(subset), match_weeks, ds[top].mean(), d1[top].mean(), d2[top].mean(),
                            dp[top].mean() if use_peer else 0, covered[top].mean() if use_peer else 0]
    for (budget,tag,src), bank in banks.items():
        result = results[budget]
        balanced(bank,result,tag,src,penalties)
        key = tag+src
        result[key+"_x"] = np.column_stack([result[key+"_x"],result.pop(key+"_equal")])
    return results
