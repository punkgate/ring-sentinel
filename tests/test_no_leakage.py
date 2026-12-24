"""Leakage proofs: features at t <= t0 must be bit-identical no matter what happens after t0."""
import numpy as np
import pandas as pd
import pytest

from ring_sentinel.features.temporal_graph import compute_features
from ring_sentinel.sim.generator import DAY, simulate


@pytest.fixture(scope="module")
def base() -> tuple[pd.DataFrame, float, pd.DataFrame]:
    df = simulate(n_events=6000, seed=42)
    t0 = float(df["ts"].median())
    return df, t0, compute_features(df)


def _assert_past_identical(ref: pd.DataFrame, new: pd.DataFrame, df: pd.DataFrame, t0: float) -> None:
    past = df.loc[df["ts"] <= t0, "event_id"].to_numpy()
    a, b = ref.loc[past].to_numpy(), new.loc[past].to_numpy()
    assert np.array_equal(a, b, equal_nan=True), f"{(~((a == b) | (np.isnan(a) & np.isnan(b)))).sum()} cells leaked"


def test_randomized_future_events(base):
    df, t0, ref = base
    rng = np.random.default_rng(0)
    mut = df.copy()
    fut = mut["ts"] > t0
    for c in ("user", "card", "device", "ip_subnet", "merchant"):
        mut.loc[fut, c] = rng.permutation(mut.loc[fut, c].to_numpy())
    mut.loc[fut, "amount"] = rng.uniform(1, 5000, fut.sum())
    mut.loc[fut, "true_is_fraud"] = 1
    mut.loc[fut, "chargeback_ts"] = mut.loc[fut, "ts"] + 14 * DAY
    _assert_past_identical(ref, compute_features(mut), df, t0)


def test_deleted_future_events(base):
    df, t0, ref = base
    _assert_past_identical(ref, compute_features(df[df["ts"] <= t0]), df, t0)


def test_injected_future_ring(base):
    """A dense ring reusing past entities right after t0, with labels arriving as early as possible."""
    df, t0, ref = base
    past = df[df["ts"] <= t0].tail(50)
    ring = past.copy()
    ring["event_id"] = df["event_id"].max() + 1 + np.arange(len(ring))
    ring["ts"] = t0 + 1.0 + np.arange(len(ring))
    ring["device"] = int(past["device"].iloc[0])
    ring["true_is_fraud"] = 1
    ring["chargeback_ts"] = ring["ts"]
    _assert_past_identical(ref, compute_features(pd.concat([df, ring], ignore_index=True)), df, t0)


def test_immature_labels_do_not_leak(base):
    """Flipping labels of past events whose chargeback has not arrived by t0 changes nothing at <= t0."""
    df, t0, ref = base
    mut = df.copy()
    immature = (mut["ts"] <= t0) & ~(mut["chargeback_ts"] < t0)
    assert immature.any()
    mut.loc[immature, "true_is_fraud"] = 1 - mut.loc[immature, "true_is_fraud"]
    mut.loc[immature, "chargeback_ts"] = np.where(mut.loc[immature, "true_is_fraud"] == 1, t0 + 1.0, np.inf)
    _assert_past_identical(ref, compute_features(mut), df, t0)


def test_past_changes_do_propagate(base):
    """Non-vacuity: the engine does react to the past, so the tests above are not trivially true."""
    df, t0, ref = base
    mut = df.copy()
    early = mut["ts"] < t0 / 2
    mut.loc[early, "true_is_fraud"] = 1
    mut.loc[early, "chargeback_ts"] = mut.loc[early, "ts"] + 1.0
    new = compute_features(mut)
    later = df.loc[df["ts"] > t0, "event_id"].to_numpy()
    assert not np.array_equal(ref.loc[later, "user_risk"].to_numpy(), new.loc[later, "user_risk"].to_numpy())


def test_input_order_irrelevant(base):
    df, _, ref = base
    shuffled = df.sample(frac=1.0, random_state=1)
    assert np.array_equal(ref.to_numpy(), compute_features(shuffled).to_numpy(), equal_nan=True)
