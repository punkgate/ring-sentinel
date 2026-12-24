"""Multi-seed experiment: the identical protocol per simulator seed, run in parallel processes."""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np

from ring_sentinel.eval.metrics import ece, net_dollar_regret, prevalence_sensitivity, regret_by_amount, reliability
from ring_sentinel.eval.stress import evaluate
from ring_sentinel.features.temporal_graph import compute_features
from ring_sentinel.models.train import DEPLOY_DAY, SPECS, TRAIN_WINDOW_DAYS, Model, select_and_fit
from ring_sentinel.serve.scorer import benchmark
from ring_sentinel.sim.generator import DAY, observed_label, simulate

DEV_SEED = 42  # used while developing the protocol; excluded from reported statistics
SEEDS = tuple(range(43, 53))  # fresh evaluation seeds, never inspected before the final run
N_EVENTS, DAYS = 225_000, 170  # same daily density as 160k / 120 d
AGE_BUCKETS = ((0, 14), (14, 30), (30, 45), (45, 55))  # label age at deploy, days
NAIVE = ("B1_tabular_naive", "B2_graph_naive")


def run_seed(seed: int, keep_model: bool = False) -> dict:
    t0 = time.perf_counter()
    ev = simulate(N_EVENTS, DAYS, seed)
    X = compute_features(ev)
    T = DEPLOY_DAY * DAY
    dev = ev[ev["ts"] < T]
    models, info = select_and_fit(dev, X.loc[np.sort(dev["event_id"].to_numpy())])

    # ---- model selection is frozen; the test window is used only below this line ----
    res = evaluate(ev, models, T, X)
    te = ev[ev["ts"] >= T].set_index("event_id").sort_index()
    Xte, y, amt = X.loc[te.index].to_numpy(), te["true_is_fraud"].to_numpy(), te["amount"].to_numpy()
    econ, calib = {}, {}
    for m, model in models.items():
        p_raw, p = model.predict(Xte, calibrated=False), model.predict(Xte)
        econ[m] = {"raw_bayes": net_dollar_regret(y, p_raw, amt), "cal_bayes": net_dollar_regret(y, p, amt),
                   "cal_val_k": net_dollar_regret(y, p, amt, model.k),
                   "by_amount": regret_by_amount(y, p, amt, model.k),
                   "prevalence": prevalence_sensitivity(y, p, amt, model.k)}
        calib[m] = {"raw": reliability(y, p_raw), "cal": reliability(y, p), "ece_raw": ece(y, p_raw), "ece_cal": ece(y, p)}

    # Phase D diagnostic: what do naive models predict for their own training rows, by label age?
    tr = ev[(ev["ts"] >= T - TRAIN_WINDOW_DAYS * DAY) & (ev["ts"] < T)].set_index("event_id").sort_index()
    Xtr, age = X.loc[tr.index].to_numpy(), (T - tr["ts"].to_numpy()) / DAY
    y_obs, y_true = observed_label(tr, T), tr["true_is_fraud"].to_numpy()
    diag: dict = {"feature_time_corr": {}}
    for m in NAIVE:
        p_tr, p_te = models[m].predict(Xtr, calibrated=False), models[m].predict(Xte, calibrated=False)
        diag[m] = {f"age[{lo},{hi})": {"mean_p": float(p_tr[b].mean()), "observed_rate": float(y_obs[b].mean()),
                                       "true_rate": float(y_true[b].mean())}
                   for lo, hi in AGE_BUCKETS for b in [(age >= lo) & (age < hi)]}
        diag[m]["test"] = {"mean_p": float(p_te.mean()), "true_rate": float(y.mean())}
    ts_tr = tr["ts"].to_numpy()
    for j, f in enumerate(X.columns):
        col = Xtr[:, j]
        ok = ~np.isnan(col)
        if col[ok].std() > 0:
            diag["feature_time_corr"][f] = float(np.corrcoef(col[ok], ts_tr[ok])[0, 1])

    out = {"seed": seed, "info": info, "results": res, "economics": econ, "calibration": calib,
           "diagnostics": diag, "runtime_s": time.perf_counter() - t0}
    if keep_model:
        P = models["P_graph_delayed_feedback"]
        out["model"] = {"booster": P.booster.model_to_string(), "init": P.init, "platt": P.platt, "k": P.k,
                        "test_event_ids": te.index.to_numpy().tolist(), "test_p": P.predict(Xte).tolist()}
    return out


def run_all(seeds: tuple[int, ...] = SEEDS, jobs: int = 5) -> tuple[list[dict], dict]:
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        runs = list(pool.map(run_seed, seeds, [s == seeds[0] for s in seeds]))
    # Latency is measured afterwards, alone on the machine (the parallel runs would distort it).
    blob = runs[0].pop("model")
    P = Model("P_graph_delayed_feedback", SPECS["P_graph_delayed_feedback"][0],
              lgb.Booster(model_str=blob["booster"]), blob["init"], tuple(blob["platt"]), blob["k"])
    lat, eids, p_stream = benchmark(simulate(N_EVENTS, DAYS, seeds[0]), P, DEPLOY_DAY * DAY)
    batch = dict(zip(blob["test_event_ids"], blob["test_p"]))
    lat["skew_max_abs_dp"] = float(np.max(np.abs(p_stream - np.array([batch[e] for e in eids]))))
    lat["seed"] = seeds[0]
    return runs, lat
