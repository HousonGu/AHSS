"""Simplex balancing of a short list of normalized historical trajectories."""
import numpy as np

GRID = ((0.1, 0.1), (0.4, 0.1), (0.1, 0.4), (0.4, 0.4))


def conditions(a, b, peer=None):
    blocks = [a, b]
    if peer is not None:
        blocks.extend([np.nan_to_num(peer), np.isfinite(peer)])
    return np.concatenate(blocks, axis=-1)


def fit_scales(panel):
    sums = squares = None
    n = 0
    for w in np.flatnonzero(panel.split == "fit"):
        rows = np.flatnonzero(panel.eligible[w])
        if not len(rows):
            continue
        fields = ["factor1", "factor2"]
        if panel.dataset == "rohlik":
            fields.append("peer_share")
        x = conditions(*(panel.window(w, rows, k, np.arange(7)) for k in fields))
        if sums is None:
            sums, squares = np.zeros(x.shape[1]), np.zeros(x.shape[1])
        sums += x.sum(0)
        squares += np.square(x).sum(0)
        n += len(x)
    if not n:
        raise ValueError("No eligible fit weeks for condition scaling")
    return np.maximum(np.sqrt(np.maximum(squares/n-(sums/n)**2, 0)), 0.1)


def simplex(v, valid):
    ordered = np.sort(np.where(valid, v, -np.inf), axis=1)[:, ::-1]
    cumulative = np.cumsum(ordered, axis=1)
    with np.errstate(invalid="ignore"):
        active = ordered > (cumulative-1)/np.arange(1, v.shape[1]+1)
    k = active.sum(1).clip(1)
    threshold = (cumulative[np.arange(len(v)), k-1]-1)/k
    return np.where(valid, np.maximum(v-threshold[:, None], 0), 0)


def balanced(bank, result, tag, src, penalties=None):
    """Solve batched convex quadratics by accelerated projected gradient."""
    diff, distance, trajectories, dates = bank
    source_key = tag+src
    base = result[source_key+"_x"]
    available = np.flatnonzero(base[:, 0] > 0)
    default = penalties is None
    if default:
        penalties = {f"{tag}{j}": pair for j, pair in enumerate(GRID)}
    for j, (prefix, (lam, gamma)) in enumerate(penalties.items()):
        key = prefix + src
        result[key] = result[source_key].copy()
        result[key+"_x"] = np.pad(base, ((0,0),(0,3)))
        for start in range(0, len(available), 512):
            rows = available[start:start+512]
            x = diff[rows].astype(float)
            valid = dates[rows] >= 0
            gram = x @ x.transpose(0,2,1) / x.shape[-1]
            matrix = gram + gamma*np.eye(diff.shape[1])
            # With γ=0, perfectly matching conditions can give a zero Hessian.
            # A finite step still solves the remaining linear distance objective.
            lipschitz = 2*np.max(np.abs(matrix).sum(2),axis=1)[:,None]
            step = 1 / np.where(lipschitz > 0, lipschitz, 1.)
            weights = valid / valid.sum(1,keepdims=True)
            v = weights
            for iteration in range(120):
                grad = 2*np.einsum("bij,bj->bi",matrix,v) + lam*distance[rows]
                updated = simplex(v-step*grad,valid)
                # Gradient mapping at a feasible iterate also tests stationarity.
                if iteration % 10 == 9:
                    g = 2*np.einsum("bij,bj->bi",matrix,updated) + lam*distance[rows]
                    if np.max(np.abs(updated-simplex(updated-step*g,valid))/step) < 1e-6:
                        weights = updated
                        break
                v = updated + iteration/(iteration+3)*(updated-weights)
                weights = updated
            residual = np.einsum("bi,bij->bj",weights,x)
            result[key][rows] = np.einsum("bi,bij->bj",weights,trajectories[rows])
            unique_weeks = (np.diff(np.sort(dates[rows],axis=1),axis=1,
                                    prepend=-2)!=0) & (np.sort(dates[rows],axis=1)>=0)
            result[key+"_x"][rows,7:] = np.column_stack([
                np.square(residual).mean(1),1/np.square(weights).sum(1),unique_weeks.sum(1)])
            # Use the same diagnostics under equal weights for the factorial comparison.
            if j==0 and default:
                equal = valid / valid.sum(1,keepdims=True)
                error = np.einsum("bi,bij->bj",equal,x)
                result[source_key+"_equal"][rows] = np.column_stack([
                    np.square(error).mean(1), valid.sum(1), unique_weeks.sum(1)])
