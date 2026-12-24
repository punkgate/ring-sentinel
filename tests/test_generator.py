import numpy as np
import pandas as pd

from ring_sentinel.sim.generator import DAY, observed_label, simulate


def test_deterministic():
    pd.testing.assert_frame_equal(simulate(4000, seed=42), simulate(4000, seed=42))
    assert not simulate(4000, seed=42).equals(simulate(4000, seed=7))


def test_shape_and_topologies():
    df = simulate(20_000, seed=42)
    assert abs(len(df) - 20_000) < 50 and df["ts"].is_monotonic_increasing
    assert set(df["fraud_type"]) == {"none", "friendly", "A", "B", "B_warmup", "C"}
    assert (df["ts"] >= 0).all() and (df["ts"] < 120 * DAY).all()
    rate = df["true_is_fraud"].mean()
    assert 0.005 < rate < 0.05, rate
    # type B rings share devices across 5-15 accounts
    b = df[df["fraud_type"] == "B"]
    assert b.groupby("device")["user"].nunique().max() >= 2
    # type C stays under the $500 rule threshold
    assert (df.loc[df["fraud_type"] == "C", "amount"] < 500).all()


def test_label_delay_and_censoring():
    df = simulate(20_000, seed=42)
    f = df["true_is_fraud"] == 1
    delay = (df.loc[f, "chargeback_ts"] - df.loc[f, "ts"]) / DAY
    assert delay.between(14, 45).all()
    assert np.isinf(df.loc[~f, "chargeback_ts"]).all()
    T = 120 * DAY
    obs = observed_label(df, T)
    assert (obs <= df["true_is_fraud"]).all()
    assert obs[(df["ts"] > T - 14 * DAY).to_numpy()].sum() == 0  # fresh fraud looks legit
    assert np.array_equal(obs, df["observed_label_at_t"].to_numpy())
