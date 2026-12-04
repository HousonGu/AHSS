"""Favorita and M5 daily retail panel loaders."""
import numpy as np
import pandas as pd
from .holidays import favorita_holiday_store_dates


def factors(base, index, columns):
    raw = pd.read_csv(base / 'train.csv', usecols=['date', 'store_nbr', 'family', 'onpromotion'], parse_dates=['date'])
    keys = raw[['store_nbr', 'family']].drop_duplicates().sort_values(['store_nbr', 'family'])
    keys['item_id'] = [f'f{i:04d}' for i in range(len(keys))]
    holiday = favorita_holiday_store_dates(pd.read_csv(base / 'stores.csv'),
        pd.read_csv(base / 'holidays_events.csv', parse_dates=['date'])).assign(holiday=True)
    raw = raw.merge(keys, validate='many_to_one').merge(holiday, on=['store_nbr', 'date'], how='left', validate='many_to_one')
    raw['holiday'] = raw.holiday.eq(True).astype(float)
    raw['promo_bin'] = np.select([raw.onpromotion >= 6, raw.onpromotion > 0], [2, 1], default=0)
    raw['date'] = raw.date.dt.strftime('%Y-%m-%d')
    matrices = [raw.pivot(index='item_id', columns='date', values=c).loc[index, columns].to_numpy()
                for c in ['promo_bin', 'holiday']]
    return matrices


def load_matrix(dataset, base):
    if dataset == 'favorita':
        raw = pd.read_csv(base / 'train.csv', usecols=['date', 'store_nbr', 'family', 'sales'])
        keys = raw[['store_nbr', 'family']].drop_duplicates().sort_values(['store_nbr', 'family'])
        keys['item_id'] = [f'f{i:04d}' for i in range(len(keys))]
        raw = raw.merge(keys, validate='many_to_one')
        matrix = raw.pivot(index='item_id', columns='date', values='sales')
        groups = keys.set_index('item_id')['family']
        first = pd.Series(pd.Timestamp('1900-01-01'), index=matrix.index)
    else:
        cal = pd.read_csv(base / 'calendar.csv', parse_dates=['date'])
        lookup = dict(zip(cal.d, cal.date.dt.strftime('%Y-%m-%d')))
        raw = pd.read_csv(base / 'sales_train_evaluation.csv')
        matrix = raw.set_index('id')[[c for c in raw if c.startswith('d_')]].rename(columns=lookup)
        groups = raw.set_index('id').item_id
        prices = pd.read_csv(base / 'sell_prices.csv', usecols=['store_id', 'item_id', 'wm_yr_wk'])
        weeks = prices.groupby(['store_id', 'item_id']).wm_yr_wk.min().reset_index()
        weeks['first'] = weeks.wm_yr_wk.map(cal.groupby('wm_yr_wk').date.min())
        first = raw[['id', 'store_id', 'item_id']].merge(weeks, validate='one_to_one').set_index('id')['first']
    return matrix, groups, first


class RetailData:
    def __init__(self, dataset, raw):
        self.dataset = dataset
        matrix, groups, first = load_matrix(dataset, raw)
        self.ids = matrix.index.to_numpy()
        self.days = list(matrix.columns)
        self.columns = {day: i for i, day in enumerate(self.days)}
        self.values = matrix.to_numpy(dtype=np.float64)
        self.groups = groups.reindex(matrix.index).to_numpy()
        self.first = first.reindex(matrix.index).to_numpy(dtype="datetime64[ns]")
        if dataset == "m5":
            meta = pd.read_csv(raw / "sales_train_evaluation.csv", usecols=["id", "store_id", "item_id", "dept_id", "cat_id", "state_id"]).set_index("id").loc[self.ids]
            static_cols = ["store_id", "item_id", "dept_id", "cat_id", "state_id"]
            cal = pd.read_csv(raw / "calendar.csv").set_index("date").loc[self.days]
            states = pd.Categorical(meta.state_id, categories=["CA", "TX", "WI"]).codes
            snap = np.stack([cal[f"snap_{s}"].to_numpy(np.float32) for s in ("CA", "TX", "WI")])
            self.factor1 = snap[states]
            event = (cal.event_name_1.notna() | cal.event_name_2.notna()).to_numpy(np.float32)
            self.factor2 = np.broadcast_to(event, self.values.shape)
            self.promo = None
        else:
            self.factor1, self.factor2 = factors(raw, matrix.index, matrix.columns)
            meta = pd.read_csv(raw / "train.csv", usecols=["store_nbr", "family"]).drop_duplicates().sort_values(["store_nbr", "family"]).reset_index(drop=True)
            meta.index = [f"f{i:04d}" for i in range(len(meta))]
            meta = meta.loc[self.ids]
            static_cols = ["store_nbr", "family"]
            p = pd.read_csv(raw / "train.csv", usecols=["date", "store_nbr", "family", "onpromotion"])
            p = p.merge(meta.reset_index(names="series_id"), on=["store_nbr", "family"], validate="many_to_one")
            self.promo = p.pivot(index="series_id", columns="date", values="onpromotion").loc[self.ids, self.days].to_numpy(np.float32)
        self.static_names = static_cols
        self.static = np.column_stack([pd.Categorical(meta[c]).codes for c in static_cols]).astype(np.int64)
        self.cardinalities = {c: int(self.static[:, i].max()) + 1 for i, c in enumerate(static_cols)}
        self.group_rows = [np.flatnonzero(self.groups == g) for g in sorted(set(self.groups))]

    def eligible(self, origin):
        return np.flatnonzero(self.first <= np.datetime64(origin) - np.timedelta64(56, "D"))

