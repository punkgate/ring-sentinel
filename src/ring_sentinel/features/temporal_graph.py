"""Strictly causal, single-pass temporal graph feature engine.

Invariant: the feature row of event i is a pure function of (a) events strictly before i in
(ts, event_id) order and (b) chargeback label arrivals with chargeback_ts < ts_i.
Every row is read *before* event i updates the state (score-then-update).
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd

ENTITIES = ("user", "card", "device", "ip_subnet", "merchant")
# Distinct counterparties per window measure bipartite sharing velocity (e.g. users per device).
COUNTERPARTY = {"user": "device", "card": "merchant", "device": "user", "ip_subnet": "user", "merchant": "user"}
WINDOWS = {"1h": 3600.0, "24h": 86400.0, "7d": 7 * 86400.0, "30d": 30 * 86400.0}
ACTIVITY_LAMBDA = math.log(2) / 86400.0         # 1-day half-life for decayed degree
RISK_LAMBDA = math.log(2) / (30 * 86400.0)      # 30-day half-life for matured-fraud risk
GROWTH_WINDOW = 86400.0
# Ages are capped: an uncapped age of long-lived entities is a calendar clock (corr 0.985 with ts),
# which lets models learn "recent = no chargeback yet" from censored labels. Cap <= training burn-in.
AGE_CAP = 30 * 86400.0
REQUIRED = ("event_id", "ts", *ENTITIES, "amount", "true_is_fraud", "chargeback_ts")


class _Entity:
    """History of one entity. Windows are (t - w, t); eviction pointers only move forward."""
    __slots__ = ("ts", "cum", "cp", "lo", "cpc", "first_seen", "dv", "dt")

    def __init__(self, t: float) -> None:
        self.ts: list[float] = []
        self.cum: list[float] = [0.0]  # prefix sums of amount
        self.cp: list[int] = []
        self.lo = [0] * len(WINDOWS)
        self.cpc = [Counter() for _ in WINDOWS]
        self.first_seen, self.dv, self.dt = t, 0.0, t

    def read(self, t: float) -> list[float]:
        out: list[float] = []
        n = len(self.ts)
        for wi, w in enumerate(WINDOWS.values()):
            lo, c = self.lo[wi], self.cpc[wi]
            while lo < n and self.ts[lo] <= t - w:
                k = self.cp[lo]
                c[k] -= 1
                if c[k] == 0:
                    del c[k]
                lo += 1
            self.lo[wi] = lo
            out += [float(n - lo), self.cum[n] - self.cum[lo], float(len(c))]
        out += [self.dv * math.exp(-ACTIVITY_LAMBDA * (t - self.dt)), min(t - self.first_seen, AGE_CAP)]
        return out

    def add(self, t: float, amount: float, cp: int) -> None:
        self.ts.append(t)
        self.cum.append(self.cum[-1] + amount)
        self.cp.append(cp)
        for c in self.cpc:
            c[cp] += 1
        self.dv = self.dv * math.exp(-ACTIVITY_LAMBDA * (t - self.dt)) + 1.0
        self.dt = t


class _Components:
    """Incremental union-find over user/card/device nodes, tracking nodes first seen in the last 24h.

    shortcut: components never split when edges age out (insert-only union-find); a windowed
    component would need dynamic connectivity (e.g. Holm et al.) — upgrade if stale merges hurt precision.
    """

    def __init__(self) -> None:
        self.parent: dict[tuple, tuple] = {}
        self.size: dict[tuple, int] = {}
        self.recent: dict[tuple, list[float]] = {}

    def find(self, x: tuple) -> tuple:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def add(self, x: tuple, t: float) -> None:
        if x not in self.parent:
            self.parent[x], self.size[x], self.recent[x] = x, 1, [t]

    def union(self, a: tuple, b: tuple) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size.pop(rb)
        self.recent[ra] += self.recent.pop(rb)

    def read(self, x: tuple, t: float) -> list[float]:
        if x not in self.parent:
            return [0.0, 0.0]
        r = self.find(x)
        self.recent[r] = [s for s in self.recent[r] if s > t - GROWTH_WINDOW]
        return [float(self.size[r]), float(len(self.recent[r]))]


def feature_names() -> list[str]:
    names = ["amount", "log_amount", "hour"]
    for k in ENTITIES:
        for w in WINDOWS:
            names += [f"{k}_cnt_{w}", f"{k}_amt_{w}", f"{k}_nuniq_{COUNTERPARTY[k]}_{w}"]
        names += [f"{k}_decayed_deg", f"{k}_age", f"{k}_risk"]
    return names + ["user_risk_2hop", "device_risk_2hop", "user_device_pair_cnt", "user_merchant_pair_cnt",
                    "user_comp_size", "user_comp_growth_24h", "device_comp_size", "device_comp_growth_24h"]


def _decayed(store: dict, key: tuple, t: float) -> float:
    v = store.get(key)
    return 0.0 if v is None else v[0] * math.exp(-RISK_LAMBDA * (t - v[1]))


_CP_IDX = [ENTITIES.index(COUNTERPARTY[k]) for k in ENTITIES]
_EMPTY = [0.0] * (3 * len(WINDOWS)) + [0.0, math.nan]


class TemporalGraphState:
    """Online state shared by batch feature building and real-time scoring (no train/serve skew).

    Callers must feed events in non-decreasing ts and call `features` before `update` for each event.
    `ids` is a tuple ordered as ENTITIES: (user, card, device, ip_subnet, merchant).
    """

    def __init__(self) -> None:
        self.ents: dict[tuple, _Entity] = {}
        self.risk: dict[tuple, list[float]] = {}
        self.user_devs: dict[int, set[int]] = {}
        self.dev_users: dict[int, set[int]] = {}
        self.ud_pairs: Counter = Counter()
        self.um_pairs: Counter = Counter()
        self.comps = _Components()
        self.t_last = -math.inf  # ts of the last ingested event: labels with cb < t_last are applied

    def apply_label(self, ids: tuple, tc: float) -> None:
        """A chargeback for an event with these entities arrived at time tc."""
        for k, x in zip(ENTITIES, ids):
            key = (k, x)
            v = self.risk.get(key)
            self.risk[key] = [1.0, tc] if v is None else [v[0] * math.exp(-RISK_LAMBDA * (tc - v[1])) + 1.0, tc]

    def features(self, t: float, amount: float, ids: tuple) -> list[float]:
        u, d, m = ids[0], ids[2], ids[4]
        row = [amount, math.log1p(amount), float((t % 86400.0) // 3600.0)]
        for k, x in zip(ENTITIES, ids):
            key = (k, x)
            e = self.ents.get(key)
            row += _EMPTY if e is None else e.read(t)
            row.append(_decayed(self.risk, key, t))
        row.append(sum(_decayed(self.risk, ("device", x), t) for x in self.user_devs.get(u, ())))
        row.append(sum(_decayed(self.risk, ("user", x), t) for x in self.dev_users.get(d, ())))
        row += [float(self.ud_pairs[(u, d)]), float(self.um_pairs[(u, m)])]
        row += self.comps.read(("user", u), t) + self.comps.read(("device", d), t)
        return row

    def update(self, t: float, amount: float, ids: tuple) -> None:
        for k, x, ci in zip(ENTITIES, ids, _CP_IDX):
            key = (k, x)
            e = self.ents.get(key)
            if e is None:
                e = self.ents[key] = _Entity(t)
            e.add(t, amount, ids[ci])
        u, c, d, m = ids[0], ids[1], ids[2], ids[4]
        self.user_devs.setdefault(u, set()).add(d)
        self.dev_users.setdefault(d, set()).add(u)
        self.ud_pairs[(u, d)] += 1
        self.um_pairs[(u, m)] += 1
        nu, nc, nd = ("user", u), ("card", c), ("device", d)
        for x in (nu, nc, nd):
            self.comps.add(x, t)
        self.comps.union(nu, nc)
        self.comps.union(nu, nd)
        self.t_last = t


def label_arrivals(df: pd.DataFrame) -> pd.DataFrame:
    """Chargeback stream: fraud rows with a finite chargeback_ts, in (chargeback_ts, event_id) order."""
    a = df[(df["true_is_fraud"].to_numpy() == 1) & np.isfinite(df["chargeback_ts"].to_numpy())]
    return a.sort_values(["chargeback_ts", "event_id"], kind="mergesort")


def validate_events(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    ts = df["ts"].to_numpy(np.float64)
    if not np.isfinite(ts).all() or df["event_id"].duplicated().any():
        raise ValueError("ts must be finite and event_id unique")
    fraud = df["true_is_fraud"].to_numpy() == 1
    if (df["chargeback_ts"].to_numpy(np.float64)[fraud] < ts[fraud]).any():
        raise ValueError("chargeback_ts before ts: a label would be visible before its event")


def compute_features(df: pd.DataFrame, state: TemporalGraphState | None = None,
                     ts_from: float = -math.inf) -> pd.DataFrame:
    """Point-in-time feature matrix indexed by event_id (sorted), for events with ts >= ts_from.

    Resume mode: pass a `state` that has already ingested exactly the events of `df` with ts < ts_from
    (e.g. a pickled snapshot). Label arrivals are still drawn from all of `df`; those already applied
    (cb < state.t_last) are skipped. The result is bit-identical to a full recompute (tested).
    """
    validate_events(df)
    st = TemporalGraphState() if state is None else state
    ev = df[df["ts"].to_numpy() >= ts_from].sort_values(["ts", "event_id"], kind="mergesort")
    if len(ev) and ev["ts"].iloc[0] < st.t_last:
        raise ValueError("events precede the state's last ingested event")
    ts, amount = ev["ts"].tolist(), ev["amount"].astype(np.float64).tolist()
    ids = list(zip(*(ev[k].astype(np.int64).tolist() for k in ENTITIES)))
    arr = label_arrivals(df)
    arr = arr[arr["chargeback_ts"].to_numpy() >= st.t_last]
    a_cb = arr["chargeback_ts"].tolist()
    a_ids = list(zip(*(arr[k].astype(np.int64).tolist() for k in ENTITIES)))

    rows: list[list[float]] = []
    ap = 0
    for i, t in enumerate(ts):
        while ap < len(a_cb) and a_cb[ap] < t:  # labels that matured strictly before t
            st.apply_label(a_ids[ap], a_cb[ap])
            ap += 1
        rows.append(st.features(t, amount[i], ids[i]))
        st.update(t, amount[i], ids[i])  # only after event i's features are frozen

    out = pd.DataFrame(rows, columns=feature_names(), index=pd.Index(ev["event_id"].to_numpy(np.int64), name="event_id"))
    return out.sort_index()
