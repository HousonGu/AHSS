"""Chronological source selection and branch-specific error calibration."""
import numpy as np
from .features import build_features
from .fusion import fit_fusion


class Regression:
    """Accumulate sufficient statistics; fit a linear predictor with intercept."""
    def __init__(self):
        self.gram = self.cross = None
        self.total = 0.

    def update(self, x, y):
        if not len(x):
            return
        gram, cross = x.T @ x, x.T @ y
        if self.gram is None:
            self.gram, self.cross = gram, cross
        else:
            self.gram += gram
            self.cross += cross
        self.total += y.sum()

    def predict(self, x):
        if self.gram is None:
            return np.zeros(len(x))
        scale = np.sqrt(np.maximum(np.diag(self.gram), 0.))
        keep = scale > 0
        beta = np.zeros(len(self.cross))
        if keep.any():
            gram = self.gram[np.ix_(keep, keep)] / np.outer(scale[keep], scale[keep])
            cross = self.cross[keep] / scale[keep]
            # A relative ridge keeps near-collinear designs from blowing up out of sample.
            beta[keep] = np.linalg.solve(gram + 1e-6 * len(cross) * np.eye(len(cross)), cross) / scale[keep]
        return x @ beta


def robust_target(delta):
    """Bound the normalized residual so a few spike rows cannot dominate the fit."""
    return np.clip(delta, -1., 5.)


def source(week, tag, method, regression, y=None, memory=None, kappa=4.):
    own, other = week[tag+"own"], week[tag+"other"]
    a, b = week[tag+"own_x"].copy(), week[tag+"other_x"].copy()
    has_a, has_b = a[:, 0] > 0, b[:, 0] > 0
    if method in ("fixed_own", "fixed_other"):
        use_b = has_b & (~has_a if method == "fixed_own" else True)
        return np.where(use_b[:, None], other, own), use_b
    a[:, :3], b[:, :3] = np.log1p(a[:, :3]), np.log1p(b[:, :3])
    disagreement = np.abs(own-other).mean(1)/np.maximum(week["mean"],1)
    x = np.column_stack([np.ones(len(a)), a, b, disagreement])
    estimate = regression.predict(x)
    correction = memory.predict(x,kappa) if memory is not None else 0.
    use_b = (estimate+correction) > 0 if method != "fixed" else np.full(len(x), regression.total > 0)
    use_b = has_b & (~has_a | use_b)
    if y is not None:
        valid = has_a & has_b & np.isfinite(y).all(1)
        delta = (np.abs(own[valid]-y[valid]).mean(1) - np.abs(other[valid]-y[valid]).mean(1))
        delta = robust_target(delta/np.maximum(week["mean"][valid], 1))
        if memory is not None and regression.gram is not None:
            memory.update(x[valid],delta-estimate[valid])
        regression.update(x[valid], delta)
    return np.where(use_b[:, None], other, own), use_b


def direct_design(d):
    n = len(d["rows"])
    cols = [np.ones((n,7)), np.log1p(d["mean"])[:,None], d["std"][:,None]/np.maximum(d["mean"][:,None],1),
            d["zero"][:,None], d["b"]/np.maximum(d["mean"][:,None],1), d["f1"], d["f2"], d["f1"]*d["f2"]]
    if "promo" in d:
        cols.append(np.minimum(d["promo"],6)/6)
    # Provide the whole planned schedule as well as the target day's fields.
    schedules = [d["f1"], d["f2"]]
    if "peer" in d:
        share = np.nan_to_num(d["peer"])
        known = np.isfinite(d["peer"]).astype(float)
        cols.extend([share, known, share*d["f1"]])
        schedules.extend([share, known])
    for schedule in schedules:
        cols.extend(schedule[:, i:i+1] for i in range(7))
    cols.extend(np.eye(7)[i:i+1] for i in range(1,7))
    return np.column_stack([np.broadcast_to(c,(n,7)).ravel() for c in cols])


class Gate:
    def __init__(self, count, constant=False):
        self.sums = np.zeros((count,3))
        self.counts = np.zeros(count)
        self.train = []
        self.constant = constant

    def design(self, d, dataset, factor, dist, y=None):
        rows = d["rows"]
        prior = self.sums.sum(0) / max(self.counts.sum(),1)
        previous = (self.sums[rows]+14*prior)/(self.counts[rows,None]+14)
        hist = np.column_stack([previous,np.log1p(self.counts[rows])]).repeat(7,axis=0)
        frame = {}
        for name, value in (("history_mean","mean"),("history_std","std"),("history_zero_fraction","zero"),
                            ("bank_size","bank"),("promo_bank_size","bank"),("holiday_bank_size","bank")):
            frame[name] = d[value].repeat(7)
        for j,names in enumerate((("promo_distance","discount_distance"),("holiday_distance","school_holiday_distance"))):
            for name in names:
                frame[name] = dist[:,j].repeat(7)
        for col,names in (("f1",("promo","discount","snap")),("f2",("school_holiday","holiday","holiday_day","event"))):
            for name in names:
                frame[name] = d[col].ravel()
        frame["onpromotion"] = d.get("promo",d["f1"]).ravel()
        parts = np.stack([d["b"],d["shape"],factor],axis=-1)
        for j,name in enumerate(("backbone_forecast","shape_retrieval","factor_retrieval")):
            frame[name] = parts[:,:,j].ravel()
        x,self.names,self.binary = build_features(frame,dataset,history=hist)
        if self.constant:
            x = np.zeros_like(x)
        if y is not None:
            actual = y.ravel()
            ok = np.isfinite(actual)
            self.train.append((x[ok],actual[ok],parts.reshape(-1,3)[ok]))
            errors = np.clip(np.abs(y[:,:,None]-parts)/np.maximum(d["mean"][:,None,None],1),0,10)
            self.sums[rows] += np.nansum(errors,axis=1)
            self.counts[rows] += np.isfinite(y).sum(1)
        return x,parts

    def fit(self):
        x,y,parts = [np.concatenate(v) for v in zip(*self.train)]
        self.train.clear()
        self.model = fit_fusion(x,y,*parts.T,feature_names=self.names,binary_features=self.binary)
