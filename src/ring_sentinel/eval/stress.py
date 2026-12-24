"""Adversarial evasion stress test: attackers mutate their test-period behaviour; models stay fixed.

No model, calibrator or threshold is ever fit on these scenarios. Selection uses the clean
validation window only (models/train.py).
"""
from __future__ import annotations

import pickle
from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd

from ring_sentinel.eval.metrics import summarize
from ring_sentinel.features.temporal_graph import TemporalGraphState, compute_features
from ring_sentinel.models.train import Model

RULE_THRESHOLD = 300.0  # attackers keep each piece below a typical manual-review rule


def _attacker_rows(df: pd.DataFrame, t_start: float) -> np.ndarray:
    return ((df["ts"] >= t_start) & ~df["fraud_type"].isin(["none", "friendly"])).to_numpy()  # friendly = real customers


def rotate_devices(df: pd.DataFrame, t_start: float, frac: float = 1.0) -> pd.DataFrame:
    """A random `frac` of attacker transactions use a never-seen device id (fingerprint spoofing)."""
    out = df.copy()
    m = _attacker_rows(out, t_start) & (np.random.default_rng(0).random(len(out)) < frac)
    out.loc[m, "device"] = out["device"].max() + 1 + np.arange(m.sum())
    return out


def split_amounts(df: pd.DataFrame, t_start: float, threshold: float = RULE_THRESHOLD, gap: float = 60.0) -> pd.DataFrame:
    """Attacker txns >= threshold become k equal pieces below it, `gap` seconds apart (same total $)."""
    df = df.reset_index(drop=True)
    big = _attacker_rows(df, t_start) & (df["amount"].to_numpy() >= threshold)
    k = np.where(big, np.floor(df["amount"].to_numpy() / threshold) + 1, 1).astype(int)
    out = df.loc[df.index.repeat(k)].copy()
    j = out.groupby(level=0).cumcount().to_numpy()
    out["amount"] = out["amount"].to_numpy() / np.repeat(k, k)
    out["ts"] = out["ts"].to_numpy() + gap * j
    out["chargeback_ts"] = out["chargeback_ts"].to_numpy() + gap * j
    out.loc[j > 0, "event_id"] = df["event_id"].max() + 1 + np.arange((j > 0).sum())
    return out.reset_index(drop=True)


def stretch_timing(df: pd.DataFrame, t_start: float, factor: float = 5.0) -> pd.DataFrame:
    """Unseen: each attacker account slows its campaign `factor`x (defeats 1h/24h velocity).

    Transactions stretched past the end of the data are dropped (the attacker runs out of time).
    """
    out = df.copy()
    m = _attacker_rows(out, t_start)
    ts = out.loc[m, "ts"]
    u0 = ts.groupby(out.loc[m, "user"]).transform("min")
    shift = (u0 + factor * (ts - u0)) - ts
    out.loc[m, "ts"] += shift
    out.loc[m, "chargeback_ts"] += shift
    return out[out["ts"] <= df["ts"].max()].reset_index(drop=True)


def identity_churn(df: pd.DataFrame, t_start: float) -> pd.DataFrame:
    """Unseen: a fresh card and a fresh IP subnet on every attacker transaction."""
    out = df.copy()
    m = _attacker_rows(out, t_start)
    out.loc[m, "card"] = out["card"].max() + 1 + np.arange(m.sum())
    out.loc[m, "ip_subnet"] = out["ip_subnet"].max() + 1 + np.arange(m.sum())
    return out


def merchant_spread(df: pd.DataFrame, t_start: float) -> pd.DataFrame:
    """Unseen: attackers abandon cash-out/shell merchants for merchants drawn like legit traffic."""
    out = df.copy()
    m = _attacker_rows(out, t_start)
    pool = out.loc[(out["ts"] < t_start) & (out["fraud_type"] == "none"), "merchant"].to_numpy()
    out.loc[m, "merchant"] = np.random.default_rng(0).choice(pool, m.sum())
    return out


def _chain(*fns: Callable) -> Callable:
    def run(df: pd.DataFrame, t: float) -> pd.DataFrame:
        for f in fns:
            df = f(df, t)
        return df
    return run


SCENARIOS: dict[str, tuple[str, Callable]] = {
    "clean": ("clean", lambda df, t: df),
    **{f"rotate_{int(f * 100)}": ("device rotation", partial(rotate_devices, frac=f)) for f in (0.25, 0.5, 1.0)},
    **{f"split_{int(s)}": ("amount splitting", partial(split_amounts, threshold=s)) for s in (100.0, 200.0, 300.0, 500.0)},
    "rotate_50+split_200": ("combination", _chain(partial(rotate_devices, frac=0.5), partial(split_amounts, threshold=200.0))),
    "rotate_100+split_300": ("combination", _chain(rotate_devices, split_amounts)),
    "unseen_stretch_x5": ("unseen", stretch_timing),
    "unseen_identity_churn": ("unseen", identity_churn),
    "unseen_merchant_spread": ("unseen", merchant_spread),
    "unseen_all": ("unseen", _chain(stretch_timing, identity_churn, merchant_spread, rotate_devices, split_amounts)),
}


def evaluate(events: pd.DataFrame, models: dict[str, Model], test_start: float,
             clean_features: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Per scenario, per model metrics on test events (ts >= test_start), true labels.

    Mutations only touch ts >= test_start, so the feature state at test_start is identical for every
    scenario (tests/test_no_leakage.py). It is built once, pickled, and each scenario replays
    only the test window from it. That is bit-identical to a full recompute (tests/test_eval_and_serve.py).
    """
    snapshot = TemporalGraphState()
    compute_features(events[events["ts"] < test_start], state=snapshot)
    blob = pickle.dumps(snapshot)
    res: dict[str, dict[str, dict[str, float]]] = {}
    for name, (_, mutate) in SCENARIOS.items():
        ev = mutate(events, test_start)
        if name == "clean":
            X = clean_features.loc[ev.loc[ev["ts"] >= test_start, "event_id"].sort_values()]
        else:
            X = compute_features(ev, state=pickle.loads(blob), ts_from=test_start)
        e = ev.set_index("event_id").loc[X.index]
        y, amt, Xte = e["true_is_fraud"].to_numpy(), e["amount"].to_numpy(), X.to_numpy()
        res[name] = {m: summarize(y, model.predict(Xte), amt, model.k) for m, model in models.items()}
        res[name]["_n_test"] = {"events": len(y), "fraud": int(y.sum()), "fraud_usd": float(amt[y == 1].sum())}
    return res
