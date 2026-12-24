"""Chronological model selection, calibration and training for the baselines, the delayed-feedback
model and the oracle ceiling.

Protocol (days; all windows half-open, see DESIGN.md section 4):
  [0, 30)     feature-state warm-up only (windows and capped ages are not yet stationary)
  [30, 85)    selection-train: labels as observed at day 85 (the same censoring a real deploy sees)
  [85, 95)    validation: labels as observed at day 140, hence fully mature (95 + 45 <= 140)
  [85, 140)   final train: labels as observed at the deploy time, day 140
  [140, 170)  test: true labels, touched only after selection (select_and_fit never receives it)
Both training windows are TRAIN_WINDOW_DAYS = 55 days long, so the backtest model and the final
model see the same label-age (censoring) structure. Hyperparameters, a Platt calibrator and the
decision multiplier k are chosen on validation with the backtest models; the final refit inherits
them. With a longer final window, the naive models' censoring bias changes and the calibrator would
not transfer (observed on seed 42: B1 over-predicted 2.3x).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from ring_sentinel.eval.metrics import ece, net_dollar_regret
from ring_sentinel.features.temporal_graph import WINDOWS, feature_names
from ring_sentinel.models.delayed_feedback import dfm_objective, lynden_bell_cdf, maturity
from ring_sentinel.sim.generator import DAY, observed_label

BURN_IN_DAY, SEL_DEPLOY_DAY, VAL_END_DAY, DEPLOY_DAY, TEST_END_DAY = 30.0, 85.0, 95.0, 140.0, 170.0
TRAIN_WINDOW_DAYS = SEL_DEPLOY_DAY - BURN_IN_DAY
MATURE_DAYS = 45.0  # dispute window: older labels are final
assert VAL_END_DAY + MATURE_DAYS <= DEPLOY_DAY, "validation labels must be mature at deploy time"
N_ROUNDS = 300
PARAMS = {
    "objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 42,
    "deterministic": True, "force_row_wise": True, "num_threads": 2, "verbose": -1,
}
# Small grid, fixed before any test result was seen. Entry 1 is the earlier fixed default.
GRID = [
    {"num_leaves": 15, "min_child_samples": 100},
    {"num_leaves": 31, "min_child_samples": 50},
    {"num_leaves": 63, "min_child_samples": 20},
    {"num_leaves": 31, "min_child_samples": 50, "feature_fraction": 0.5, "lambda_l2": 10.0},
]
K_GRID = np.unique(np.append(np.geomspace(0.05, 20, 25), 1.0))
ALL_FEATURES = feature_names()
# Static tabular: amount/time + user & card velocity. No sharing counts, components or label propagation.
TABULAR = ["amount", "log_amount", "hour"] + [
    f"{k}_{m}_{w}" for k in ("user", "card") for m in ("cnt", "amt") for w in WINDOWS
] + [f"{k}_{x}" for k in ("user", "card") for x in ("decayed_deg", "age")]
SPECS = {  # name -> (features, label mode)
    "B1_tabular_naive": (TABULAR, "naive"),
    "B2_graph_naive": (ALL_FEATURES, "naive"),
    "B2_graph_matured_only": (ALL_FEATURES, "matured"),
    "P_graph_delayed_feedback": (ALL_FEATURES, "dfm"),
    "ORACLE_graph_true_labels": (ALL_FEATURES, "oracle"),
}
DEPLOYABLE = [m for m in SPECS if not m.startswith("ORACLE")]


@dataclass
class Model:
    name: str
    features: list[str]
    booster: lgb.Booster
    init: float = 0.0  # raw-score offset (custom objectives get no boost_from_average)
    platt: tuple[float, float] | None = None  # p = sigmoid(a * logit + b), fit on validation only
    k: float = 1.0  # decline iff p*c_fn > k*(1-p)*c_fp, k chosen on validation only
    params: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.idx = np.array([ALL_FEATURES.index(f) for f in self.features])

    def predict(self, X: np.ndarray, num_threads: int = 0, calibrated: bool = True) -> np.ndarray:
        """X has columns in ALL_FEATURES order; returns P(fraud)."""
        z = self.booster.predict(X[:, self.idx], raw_score=True, num_threads=num_threads) + self.init
        if calibrated and self.platt is not None:
            z = self.platt[0] * z + self.platt[1]
        return 1.0 / (1.0 + np.exp(-z))


def _fit(name: str, X: np.ndarray, y: np.ndarray, features: list[str], params: dict, **custom) -> Model:
    idx = [ALL_FEATURES.index(f) for f in features]
    ds = lgb.Dataset(X[:, idx], label=y, feature_name=features, init_score=custom.get("init_score"),
                     free_raw_data=False)
    full = PARAMS | params | ({"objective": custom["objective"]} if "objective" in custom else {})
    booster = lgb.train(full, ds, num_boost_round=N_ROUNDS)
    return Model(name, features, booster, custom.get("init", 0.0), params=params)


def fit_models(events: pd.DataFrame, X: pd.DataFrame, deploy_ts: float,
               params: dict[str, dict] | None = None) -> tuple[dict[str, Model], dict]:
    """Fit every SPECS model on the TRAIN_WINDOW_DAYS before deploy_ts, labels observable at deploy_ts."""
    params = params or {}
    ev = events.set_index("event_id").loc[X.index]
    lo = max(BURN_IN_DAY * DAY, deploy_ts - TRAIN_WINDOW_DAYS * DAY)
    tr = ((ev["ts"] >= lo) & (ev["ts"] < deploy_ts)).to_numpy()
    Xtr, evtr = X.to_numpy()[tr], ev[tr]
    ts = evtr["ts"].to_numpy()
    y_obs = observed_label(evtr, deploy_ts)
    y_true = evtr["true_is_fraud"].to_numpy()
    age = deploy_ts - ts

    seen = y_obs == 1
    grid, F_grid = lynden_bell_cdf((evtr["chargeback_ts"].to_numpy() - ts)[seen], age[seen])
    F = maturity(age, grid, F_grid)
    prior = np.clip(y_obs.sum() / F.sum(), 1e-6, 0.5)
    init = float(np.log(prior / (1 - prior)))
    mature = age >= MATURE_DAYS * DAY

    models: dict[str, Model] = {}
    for name, (feats, mode) in SPECS.items():
        p = params.get(name, {})
        if mode == "naive":
            models[name] = _fit(name, Xtr, y_obs, feats, p)
        elif mode == "matured":
            models[name] = _fit(name, Xtr[mature], y_obs[mature], feats, p)
        elif mode == "dfm":
            models[name] = _fit(name, Xtr, y_obs, feats, p, objective=dfm_objective(F),
                                init_score=np.full(len(y_obs), init), init=init)
        else:
            models[name] = _fit(name, Xtr, y_true, feats, p)
    info = {
        "n_train": int(tr.sum()), "n_train_matured": int(mature.sum()),
        "train_true_fraud": int(y_true.sum()), "train_observed_fraud": int(y_obs.sum()),
        "dfm_prior_estimate": float(prior), "train_true_rate": float(y_true.mean()),
        "maturity_curve": {f"{d}d": float(maturity(np.array([d * DAY]), grid, F_grid)[0]) for d in (14, 20, 25, 30, 35, 45)},
    }
    return models, info


def fit_platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    z = np.log(np.clip(p, 1e-12, 1 - 1e-12) / np.clip(1 - p, 1e-12, 1)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def select_and_fit(events: pd.DataFrame, X: pd.DataFrame) -> tuple[dict[str, Model], dict]:
    """Model selection + calibration on validation, then the final refit. Receives NO test-period rows."""
    if (events["ts"] >= DEPLOY_DAY * DAY).any():
        raise ValueError("select_and_fit must not see events at or after the deploy time")
    ev = events.set_index("event_id").loc[X.index]
    va = ((ev["ts"] >= SEL_DEPLOY_DAY * DAY) & (ev["ts"] < VAL_END_DAY * DAY)).to_numpy()
    y_va = observed_label(ev[va], DEPLOY_DAY * DAY)  # mature by construction (assert above)
    amt_va, X_va = ev["amount"].to_numpy()[va], X.to_numpy()[va]

    val_pred: dict[str, list[np.ndarray]] = {m: [] for m in SPECS}
    for cfg in GRID:
        backtest, _ = fit_models(events, X, SEL_DEPLOY_DAY * DAY, {m: cfg for m in SPECS})
        for m, model in backtest.items():
            val_pred[m].append(model.predict(X_va))

    best, sel = {}, {}
    for m in SPECS:
        aps = [float(average_precision_score(y_va, p)) for p in val_pred[m]]
        i = int(np.argmax(aps))
        p = val_pred[m][i]
        a, b = fit_platt(p, y_va)
        pc = 1.0 / (1.0 + np.exp(-(a * np.log(np.clip(p, 1e-12, 1) / np.clip(1 - p, 1e-12, 1)) + b)))
        regrets = [net_dollar_regret(y_va, pc, amt_va, k)["regret"] for k in K_GRID]
        k = float(K_GRID[int(np.argmin(regrets))])
        best[m] = GRID[i]
        sel[m] = {"grid_index": i, "val_pr_auc_by_cfg": aps, "platt": [a, b], "k": k,
                  "val_ece_raw": ece(y_va, p), "val_ece_cal": ece(y_va, pc),
                  "val_regret_at_k": float(min(regrets)), "val_regret_at_k1": float(regrets[list(K_GRID).index(1.0)])}

    final, info = fit_models(events, X, DEPLOY_DAY * DAY, best)
    for m, model in final.items():
        model.platt, model.k = tuple(sel[m]["platt"]), sel[m]["k"]
    info["selection"] = sel
    info["n_val"], info["val_fraud"] = int(va.sum()), int(y_va.sum())
    return final, info
