"""Daily panel access and the shared frozen forecast."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

FACTORS = {"favorita": ("promo_bin", "holiday"), "m5": ("snap", "event"),
           "rossmann": ("promo", "school_holiday"), "rohlik": ("discount", "holiday")}


def save_week(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez(stream, **arrays)
            stream.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


class Panel:
    def __init__(self, path, quick=False):
        self.dataset = path.stem
        with np.load(path, allow_pickle=False) as f:
            self.__dict__.update({k: f[k] for k in f.files})
        self.pos = np.searchsorted(self.dates, self.origins)
        if quick:
            # Use real related series with coverage in both shortened splits.
            dev = np.flatnonzero(self.split == "dev")[:3]
            test = np.flatnonzero(self.split == "test")[:2]
            usable = self.eligible[np.r_[dev, test]].all(0)
            ids = np.flatnonzero(usable)
            if not len(ids):
                raise ValueError("No common quick-run series")
            members = ids[self.group_id[ids] == self.group_id[ids[0]]][:16]
            self.eligible[:, ~np.isin(np.arange(len(self.series_id)), members)] = False
            self.reference &= self.eligible
            self.split[(self.split != "fit") & ~np.isin(np.arange(len(self.split)), np.r_[dev,test])] = "skip"
        self.groups = [np.flatnonzero(self.group_id == g) for g in np.unique(self.group_id[self.eligible.any(0)])]
        self.peer_cuts = []
        if self.dataset == "rohlik":
            values = []
            for w in np.flatnonzero(self.split == "fit"):
                rows = np.flatnonzero(self.eligible[w])
                cols = self.pos[w] + np.arange(7)
                avg = peer_mean(self.factor1[np.ix_(rows, cols)], self.peer_share[np.ix_(rows, cols)])
                values.extend(avg[np.isfinite(avg)])
            if values:
                self.peer_cuts = np.quantile(values, [1/3, 2/3])

    def window(self, w, rows, field, offset):
        return getattr(self, field)[np.ix_(rows, self.pos[w] + offset)]


def peer_mean(promo, share):
    valid = (promo > 0) & np.isfinite(share)
    count = valid.sum(1)
    return np.divide(np.where(valid, share, 0).sum(1), count,
                     out=np.full(len(count), np.nan), where=count > 0)


class Backbone:
    def __init__(self, path, device, batch):
        self.path, self.device, self.batch = path, device, batch
        self.model = None

    def predict(self, p, w, rows):
        import torch
        from chronos import Chronos2Pipeline
        if self.model is None:
            self.model = Chronos2Pipeline.from_pretrained(str(self.path), device_map=self.device)
        result = []
        for start in range(0, len(rows), self.batch):
            part = rows[start:start + self.batch]
            frames = []
            for offset in (np.arange(-56, 0), np.arange(7)):
                dates = pd.DatetimeIndex(p.dates[p.pos[w] + offset])
                df = pd.DataFrame(dict(item_id=np.repeat(p.series_id[part], len(offset)),
                                       timestamp=np.tile(dates, len(part))))
                if offset[0] < 0:
                    df["target"] = p.window(w, part, "y", offset).ravel().astype("float32")
                for day in range(7):
                    df[f"weekday_{day}"] = np.tile((dates.dayofweek == day).astype(float), len(part))
                for j, name in enumerate(FACTORS[p.dataset], 1):
                    df[name] = p.window(w, part, f"factor{j}", offset).ravel()
                frames.append(df)
            with torch.inference_mode():
                pred = self.model.predict_df(frames[0], future_df=frames[1], prediction_length=7,
                    context_length=56, quantile_levels=[0.5], batch_size=self.batch, cross_learning=False,
                    validate_inputs=True, freq="D", id_column="item_id", timestamp_column="timestamp", target="target")
            keys = ["item_id", "timestamp"]
            aligned = frames[1][keys].merge(pred[keys + ["0.5"]], on=keys, how="left", validate="one_to_one")
            y = aligned["0.5"].to_numpy().reshape(-1, 7)
            if not np.isfinite(y).all():
                raise ValueError("Missing or invalid Chronos forecast")
            result.append(np.maximum(y, 0))
        return np.concatenate(result)
