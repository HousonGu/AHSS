"""Export standardized daily retail matrices and weekly query masks."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from download import DATA, SOURCES
from retail_data.retail import RetailData
from retail_data.rohlik import RohlikData
from retail_data.rossmann import RossmannData

EXPECTED = {"favorita": (25, 311850), "m5": (52, 11053322),
            "rossmann": (26, 196630), "rohlik": (26, 283185)}


def retail_schedule(dataset):
    if dataset == "favorita":
        path = Path(__file__).resolve().parents[1] / "src" / "retail_data" / "favorita_origins.json"
        return json.loads(path.read_text())
    dates = pd.date_range("2011-03-28", "2016-05-16", freq="7D").strftime("%Y-%m-%d").tolist()
    return {"fit": dates[:-104], "dev": dates[-104:-52], "test": dates[-52:]}


def peer_context(discount, groups):
    share = np.full(discount.shape, np.nan, dtype=np.float32)
    count = np.zeros(discount.shape, dtype=np.int32)
    for rows in groups:
        values = discount[rows]
        known = np.isfinite(values)
        n = known.sum(axis=0) - known.astype(int)
        total = np.nansum(values, axis=0) - np.where(known, values, 0)
        share[rows] = np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)
        count[rows] = n
    return share, count


def build(dataset, raw):
    if dataset in ("favorita", "m5"):
        panel = RetailData(dataset, raw)
        group_rows = panel.group_rows
        days = panel.days
        arrays = dict(y=panel.values, factor1=panel.factor1, factor2=panel.factor2)
        schedule = retail_schedule(dataset)
        if panel.promo is not None:
            arrays["promo_count"] = panel.promo
    else:
        panel = (RohlikData if dataset == "rohlik" else RossmannData)(raw)
        group_rows = panel.groups
        days = panel.dates
        schedule = panel.schedule
        arrays = dict(y=panel.arr["Sales"])
        if dataset == "rohlik":
            arrays.update(factor1=panel.arr["Discount"], factor2=panel.arr["Holiday"])
            arrays["peer_share"], arrays["peer_count"] = peer_context(arrays["factor1"], group_rows)
        else:
            arrays.update(factor1=panel.arr["Promo"], factor2=panel.arr["SchoolHoliday"], open=panel.arr["Open"])

    group_id = np.empty(len(panel.ids), dtype=np.int32)
    for i, rows in enumerate(group_rows):
        group_id[rows] = i
    dates = pd.DatetimeIndex(days)
    origins = [d for split in ("fit", "dev", "test") for d in schedule[split]]
    splits = [s for s in ("fit", "dev", "test") for _ in schedule[s]]
    eligible = np.zeros((len(origins), len(panel.ids)), dtype=bool)
    reference = np.zeros_like(eligible)
    for i, origin in enumerate(origins):
        positions = dates.get_indexer(pd.date_range(pd.Timestamp(origin) - pd.Timedelta(days=56), periods=63))
        if (positions < 0).any():
            raise ValueError(f"{dataset}: missing calendar day at {origin}")
        rows = panel.eligible(origin)
        eligible[i, rows] = True
        complete = np.isfinite(arrays["y"][np.ix_(rows, positions[-7:])]).all(axis=1)
        if splits[i] == "test" and not complete.all():
            raise ValueError(f"{dataset}: missing test sales at {origin}")
        if dataset == "favorita":
            target = np.ix_(rows, positions[-7:])
            joint = (arrays["factor1"][target] == 2) & (arrays["factor2"][target] == 1)
            complete &= ~joint.any(axis=1)
        reference[i, rows] = complete
    arrays.update(reference=reference, series_id=np.asarray(panel.ids, dtype=str), group_id=group_id,
                  dates=dates.to_numpy(dtype="datetime64[D]"), origins=np.asarray(origins, dtype="datetime64[D]"),
                  split=np.asarray(splits), eligible=eligible)
    return arrays


def clean(dataset, raw_dir, out_dir):
    arrays = build(dataset, raw_dir / dataset)
    test = arrays["split"] == "test"
    observed = (int(test.sum()), int(arrays["eligible"][test].sum()) * 7)
    print(f"{dataset}: test (origins, forecast days) = {observed}, expected = {EXPECTED[dataset]}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_dir, prefix=f".{dataset}-", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(path, out_dir / f"{dataset}.npz")
    finally:
        path.unlink(missing_ok=True)
    if observed != EXPECTED[dataset]:
        print(f"{dataset}: coverage differs; reconcile before comparing published scores", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=list(SOURCES))
    parser.add_argument("--raw-dir", type=Path, default=DATA / "raw")
    parser.add_argument("--out-dir", type=Path, default=DATA / "clean")
    args = parser.parse_args()
    for dataset in args.datasets:
        clean(dataset, args.raw_dir, args.out_dir)
