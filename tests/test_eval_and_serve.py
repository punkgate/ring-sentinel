import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from ring_sentinel.eval.metrics import DISPUTE_FEE, ece, net_dollar_regret, recall_at_fpr
from ring_sentinel.eval.stress import RULE_THRESHOLD, SCENARIOS, rotate_devices, split_amounts
from ring_sentinel.features.temporal_graph import TemporalGraphState, compute_features
from ring_sentinel.models.train import ALL_FEATURES, DEPLOY_DAY, PARAMS, Model, fit_platt, select_and_fit
from ring_sentinel.serve.scorer import benchmark
from ring_sentinel.sim.generator import DAY, simulate


def test_recall_at_fpr_respects_budget():
    y = np.array([0] * 1000 + [1] * 10)
    s = np.concatenate([np.arange(1000) / 1000, [0.9995] * 5 + [0.5] * 5])
    assert recall_at_fpr(y, s, 0.001) == 0.5  # 1 FP allowed: threshold = 2nd-highest negative 0.998
    fpr = (s[:1000] > np.sort(s[:1000])[::-1][1]).mean()
    assert fpr <= 0.001


def test_ece_and_regret():
    y, p = np.array([0, 0, 1, 1]), np.array([0.0, 0.0, 1.0, 1.0])
    assert ece(y, p) == 0.0 and ece(y, 1 - p) == 1.0
    amt = np.array([100.0, 100.0, 50.0, 50.0])
    r = net_dollar_regret(y, np.zeros(4), amt)  # approve everything: lose both frauds + fees
    assert r["regret"] == pytest.approx(100 + 2 * DISPUTE_FEE) and r["friction_cost"] == 0


@pytest.fixture(scope="module")
def stream():
    return simulate(6000, seed=42)


def test_mutations(stream):
    t = float(stream["ts"].median())
    att = (stream["ts"] >= t) & ~stream["fraud_type"].isin(["none", "friendly"])
    sp = split_amounts(stream, t)
    att_sp = (sp["ts"] >= t) & ~sp["fraud_type"].isin(["none", "friendly"])
    assert sp.loc[att_sp, "amount"].sum() == pytest.approx(stream.loc[att, "amount"].sum())
    assert (sp.loc[att_sp, "amount"] < RULE_THRESHOLD).all() and sp["event_id"].is_unique
    rot = rotate_devices(stream, t)
    assert rot.loc[~att, "device"].equals(stream.loc[~att, "device"])
    assert rot.loc[att, "device"].is_unique and not rot.loc[att, "device"].isin(stream["device"]).any()


def test_streaming_scores_equal_batch(stream):
    """No train/serve skew: the online scorer reproduces batch features + predictions exactly."""
    X = compute_features(stream)
    y = stream.set_index("event_id").loc[X.index, "true_is_fraud"].to_numpy()
    booster = lgb.train(PARAMS, lgb.Dataset(X.to_numpy(), label=y), num_boost_round=20)
    model = Model("t", ALL_FEATURES, booster)
    t = float(stream["ts"].quantile(0.7))
    lat, eids, p = benchmark(stream, model, t, n_score=500)
    assert lat["n"] == 500
    assert np.array_equal(p, model.predict(X.loc[eids].to_numpy()))


def _key_rows(df, mask):
    cols = ["event_id", "ts", "user", "card", "device", "ip_subnet", "merchant", "amount", "true_is_fraud", "chargeback_ts"]
    return df.loc[mask, cols].sort_values("event_id").reset_index(drop=True)


@pytest.mark.parametrize("name", [s for s in SCENARIOS if s != "clean"])
def test_scenarios_touch_only_future_attackers(stream, name):
    t = float(stream["ts"].median())
    mut = SCENARIOS[name][1](stream, t)
    keep = lambda d: (d["ts"] < t) | d["fraud_type"].isin(["none", "friendly"])  # noqa: E731
    pd.testing.assert_frame_equal(_key_rows(stream, keep(stream)), _key_rows(mut, keep(mut)))
    assert mut["event_id"].is_unique


def test_resumed_features_equal_full_recompute(stream):
    """Stress-test speed-up: replaying the test window from a pickled snapshot is bit-identical."""
    t = float(stream["ts"].quantile(0.6))
    mut = SCENARIOS["unseen_all"][1](stream, t)
    snap = TemporalGraphState()
    compute_features(stream[stream["ts"] < t], state=snap)
    resumed = compute_features(mut, state=pickle.loads(pickle.dumps(snap)), ts_from=t)
    full = compute_features(mut)
    assert np.array_equal(resumed.to_numpy(), full.loc[resumed.index].to_numpy(), equal_nan=True)
    assert len(resumed) == int((mut["ts"] >= t).sum())


def test_selection_refuses_test_period(stream):
    late = stream.assign(ts=stream["ts"] + DEPLOY_DAY * DAY)
    with pytest.raises(ValueError, match="deploy time"):
        select_and_fit(late, pd.DataFrame(index=late["event_id"]))


def test_platt_recovers_known_miscalibration():
    rng = np.random.default_rng(0)
    p_true = rng.beta(0.5, 20, 200_000)
    y = (rng.random(len(p_true)) < p_true).astype(int)
    p_model = 1 / (1 + np.exp(-(0.5 * np.log(p_true / (1 - p_true)) - 1.5)))  # under-confident and too low
    a, b = fit_platt(p_model, y)
    pc = 1 / (1 + np.exp(-(a * np.log(p_model / (1 - p_model)) + b)))
    assert ece(y, pc) < 0.2 * ece(y, p_model)
