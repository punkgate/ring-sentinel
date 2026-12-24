"""Deterministic payment-event simulator with three injected fraud topologies.

Entity id layout (all ints, one namespace per entity type), with U users:
  users     [0, U) legit, then fraud accounts
  cards     [0, U) primary, [U, 2U) secondary, then stolen cards
  devices   [0, U) home (20% shared by a household), [U, 2U) second device, [2U, 2U+P) public pool, then fraud devices
  subnets   [0, H) residential, [H, H+50) mobile carrier NAT, [H+50, H+80) VPN/hosting
  merchants [0, M) legit, then shell merchants
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

DAY = 86400.0
N_CARRIER = 50
N_VPN = 30
COLUMNS = ["ts", "user", "card", "device", "ip_subnet", "merchant", "amount", "fraud_type", "true_is_fraud"]


def chargeback_delays(rng: np.random.Generator, n: int, median_days: float = 25.0,
                      sigma: float = 0.35, lo_days: float = 14.0, hi_days: float = 45.0) -> np.ndarray:
    """Log-normal reporting delay truncated to [lo, hi] days, via inverse-CDF sampling (seconds)."""
    mu = np.log(median_days)
    a, b = norm.cdf((np.log(lo_days) - mu) / sigma), norm.cdf((np.log(hi_days) - mu) / sigma)
    return np.exp(mu + sigma * norm.ppf(rng.uniform(a, b, n))) * DAY


def observed_label(df: pd.DataFrame, t: float) -> np.ndarray:
    """Label a model trained at time t can see: fraud whose chargeback has arrived by t."""
    return ((df["true_is_fraud"].to_numpy() == 1) & (df["chargeback_ts"].to_numpy() <= t)).astype(np.int8)


def simulate(n_events: int = 160_000, days: int = 120, seed: int = 42) -> pd.DataFrame:
    """Default: 30-day state warm-up + 90-day study window (see models/train.py for the split)."""
    if n_events < 2000 or days < 60:
        raise ValueError("need n_events >= 2000 and days >= 60 (type C needs 35+ days of account history)")
    rng = np.random.default_rng(seed)
    horizon = days * DAY
    U = n_events // 20
    M = max(50, n_events // 150)
    H = max(10, U // 3)
    P = max(5, U // 50)
    nxt = {"user": U, "card": 2 * U, "device": 2 * U + P, "merchant": M}

    def new(kind: str) -> int:
        nxt[kind] += 1
        return nxt[kind] - 1

    # Hard negatives: merchants launching mid-period, users joining mid-period, shared household devices.
    launch = np.where(rng.random(M) < 0.2, rng.uniform(0, days, M), 0.0)
    merch_w = (rng.pareto(1.2, M) + 1.0) * np.where(launch > 0, 0.1, 1.0)
    merch_w /= merch_w.sum()
    live0 = np.flatnonzero(launch == 0)
    join = np.where(rng.random(U) < 0.3, rng.uniform(0, days - 5, U), 0.0)
    activity = rng.lognormal(0.0, 1.0, U) * (days - join) / days  # constant per-day rate after joining
    activity /= activity.sum()
    has_second_card = rng.random(U) < 0.3
    home_sub = rng.integers(0, H, U)
    home_dev = np.arange(U)
    household = rng.random(U) < 0.2
    partner = rng.integers(0, U, U)
    home_dev[household] = partner[household]
    home_sub[household] = home_sub[partner[household]]
    vpn = H + N_CARRIER

    fraud: list[tuple] = []
    scale = n_events / 120_000

    # Type A: card-testing velocity burst — micro-txns on a stolen PAN, then one large hit.
    for _ in range(max(1, round(30 * scale))):
        t = rng.uniform(1, days - 1) * DAY
        u, c, d, s = new("user"), new("card"), new("device"), vpn + int(rng.integers(N_VPN))
        for _ in range(int(rng.integers(10, 41))):
            t += rng.exponential(30.0)
            fraud.append((t, u, c, d, s, int(rng.choice(live0)), round(rng.uniform(0.5, 3.0), 2), "A", 1))
        t += rng.exponential(600.0)
        fraud.append((t, u, c, d, s, int(rng.choice(M, p=merch_w)), round(rng.uniform(100, 900), 2), "A", 1))

    # Type B: mule ring — 5-15 new accounts rotating a shared device/subnet pool, then a 24h bust-out.
    cashout = rng.choice(live0, 10, replace=False)
    for _ in range(max(1, round(25 * scale))):
        start, warm = rng.uniform(1, days - 12) * DAY, rng.uniform(3, 10) * DAY
        devs = [new("device") for _ in range(int(rng.integers(2, 5)))]
        subs = vpn + rng.choice(N_VPN, int(rng.integers(2, 4)), replace=False)
        ring_merch = rng.choice(cashout, int(rng.integers(1, 4)), replace=False)
        for _ in range(int(rng.integers(5, 16))):
            u, c = new("user"), new("card")
            for _ in range(int(rng.integers(2, 6))):
                fraud.append((start + rng.uniform(0, warm), u, c, devs[rng.integers(len(devs))],
                              int(subs[rng.integers(len(subs))]), int(rng.choice(live0)),
                              round(rng.uniform(5, 40), 2), "B_warmup", 0))
            for _ in range(int(rng.integers(1, 4))):
                fraud.append((start + warm + rng.uniform(0, DAY), u, c, devs[rng.integers(len(devs))],
                              int(subs[rng.integers(len(subs))]), int(ring_merch[rng.integers(len(ring_merch))]),
                              round(rng.uniform(200, 1500), 2), "B", 1))

    # Type C: low-and-slow collusion — aged accounts, home device, sub-$500 txns to a shell merchant.
    founders = np.flatnonzero(join == 0)
    aged = founders[activity[founders] >= np.median(activity[founders])]
    for _ in range(max(1, round(20 * scale))):
        shell, start = new("merchant"), rng.uniform(35, days - 25) * DAY
        for u in rng.choice(aged, int(rng.integers(3, 9)), replace=False):
            t = start + rng.uniform(0, 2 * DAY)
            for _ in range(int(rng.integers(4, 13))):
                t += rng.exponential(2 * DAY)
                if t >= horizon:
                    break
                fraud.append((t, int(u), int(u), int(home_dev[u]), int(home_sub[u]), shell,
                              round(rng.uniform(100, 480), 2), "C", 1))

    # Legit hard negative: digital-goods micro-purchase bursts (look like card testing, but on home devices).
    digital = rng.choice(live0, 20, replace=False)
    for _ in range(round(n_events * 0.01 / 6)):
        u = int(rng.choice(U, p=activity))
        t, m = rng.uniform(join[u], days - 0.01) * DAY, int(digital[rng.integers(20)])
        for _ in range(int(rng.integers(3, 11))):
            t += rng.exponential(90.0)
            fraud.append((t, u, u, int(home_dev[u]), int(home_sub[u]), m, round(rng.uniform(0.99, 4.99), 2), "none", 0))

    n = n_events - len(fraud)
    lu = rng.choice(U, n, p=activity)
    day = np.floor(join[lu] + rng.random(n) * (days - join[lu]))
    day = np.maximum(day, np.ceil(join[lu]))  # never before the user joined
    hour_p = 1.0 + 0.8 * np.sin(2 * np.pi * (np.arange(24) - 8) / 24)
    ts = day * DAY + rng.choice(24, n, p=hour_p / hour_p.sum()) * 3600.0 + rng.uniform(0, 3600, n)
    card = np.where(has_second_card[lu] & (rng.random(n) < 0.3), U + lu, lu)
    r = rng.random(n)
    device = np.where(r < 0.005, 2 * U + rng.integers(0, P, n), np.where(r < 0.15, U + lu, home_dev[lu]))
    subnet = np.where(rng.random(n) < 0.8, home_sub[lu], H + rng.integers(0, N_CARRIER, n))
    merchant = rng.choice(M, n, p=merch_w)
    early = launch[merchant] * DAY > ts
    merchant[early] = rng.choice(live0, int(early.sum()))
    kind = rng.random(n)
    amount = np.where(kind < 0.03, rng.lognormal(np.log(500), 0.6, n),
                      np.where(kind < 0.07, rng.uniform(0.5, 5.0, n), rng.lognormal(np.log(35), 0.9, n)))
    friendly = rng.random(n) < 0.002  # first-party disputes: chargebacks no feature can predict
    legit = pd.DataFrame({
        "ts": ts, "user": lu, "card": card, "device": device, "ip_subnet": subnet, "merchant": merchant,
        "amount": np.round(amount, 2), "fraud_type": np.where(friendly, "friendly", "none"),
        "true_is_fraud": friendly.astype(int),
    })

    df = pd.concat([legit, pd.DataFrame(fraud, columns=COLUMNS)], ignore_index=True)
    df = df[df["ts"] < horizon].sort_values("ts", kind="mergesort", ignore_index=True)
    df = df.astype({c: np.int64 for c in ("user", "card", "device", "ip_subnet", "merchant")})
    df["true_is_fraud"] = df["true_is_fraud"].astype(np.int8)
    df.insert(0, "event_id", np.arange(len(df), dtype=np.int64))
    is_fraud = df["true_is_fraud"].to_numpy() == 1
    cb = np.full(len(df), np.inf)
    cb[is_fraud] = df["ts"].to_numpy()[is_fraud] + chargeback_delays(rng, int(is_fraud.sum()))
    df["chargeback_ts"] = cb
    df["observed_label_at_t"] = observed_label(df, horizon)
    return df
