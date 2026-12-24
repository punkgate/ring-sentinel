"""Ranking, calibration and cost-sensitive decision metrics (all evaluated on TRUE labels)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

FRICTION_FIXED = 5.0    # $ per wrongly declined legit checkout (support contact, retry)
FRICTION_RATE = 0.10    # fraction of a declined legit amount lost (abandonment / margin)
DISPUTE_FEE = 15.0      # $ chargeback fee on top of the stolen amount


def recall_at_fpr(y: np.ndarray, s: np.ndarray, max_fpr: float) -> float:
    """Best recall with FPR <= max_fpr, flagging s > thr (ties at thr are not flagged)."""
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(max_fpr * len(neg)))
    thr = neg[k] if k < len(neg) else -np.inf
    return float((s[y == 1] > thr).mean())


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    gap = np.abs(np.bincount(b, y, n_bins) - np.bincount(b, p, n_bins))  # per-bin |Σy - Σp|
    return float(gap.sum() / len(y))


def decision_costs(amount: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cost of declining a legit txn, cost of approving a fraud txn)."""
    return FRICTION_FIXED + FRICTION_RATE * amount, amount + DISPUTE_FEE


AMOUNT_EDGES = (0.0, 10.0, 100.0, 500.0, np.inf)
PREVALENCE_WEIGHTS = (0.25, 0.5, 1.0, 2.0, 4.0)
RELIABILITY_EDGES = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def declines(p: np.ndarray, amount: np.ndarray, k: float = 1.0) -> np.ndarray:
    """Cost-sensitive rule: decline iff p*c_fn > k*(1-p)*c_fp. k = 1 is Bayes-optimal for calibrated p."""
    c_fp, c_fn = decision_costs(amount)
    return p * c_fn > k * (1 - p) * c_fp


def net_dollar_regret(y: np.ndarray, p: np.ndarray, amount: np.ndarray, k: float = 1.0) -> dict[str, float]:
    """Regret vs perfect foresight (cost 0) = false-decline friction + approved-fraud loss."""
    c_fp, c_fn = decision_costs(amount)
    decline = declines(p, amount, k)
    fd, missed = decline & (y == 0), ~decline & (y == 1)
    fp_cost, fn_cost = float(c_fp[fd].sum()), float(c_fn[missed].sum())
    return {"regret": fp_cost + fn_cost, "friction_cost": fp_cost, "fraud_loss": fn_cost,
            "n_false_declines": int(fd.sum()), "n_missed_fraud": int(missed.sum()),
            "approve_all_loss": float(c_fn[y == 1].sum()), "decline_rate": float(decline.mean())}


def regret_by_amount(y: np.ndarray, p: np.ndarray, amount: np.ndarray, k: float = 1.0) -> dict[str, dict[str, float]]:
    out = {}
    for lo, hi in zip(AMOUNT_EDGES[:-1], AMOUNT_EDGES[1:]):
        m = (amount >= lo) & (amount < hi)
        out[f"[{lo:g},{hi:g})"] = net_dollar_regret(y[m], p[m], amount[m], k) | {"n": int(m.sum()), "fraud": int(y[m].sum())}
    return out


def prevalence_sensitivity(y: np.ndarray, p: np.ndarray, amount: np.ndarray, k: float = 1.0) -> dict[str, dict[str, float]]:
    """Fixed decisions, fraud rows re-weighted by w (= prevalence scaled by w; the model is not told)."""
    r = net_dollar_regret(y, p, amount, k)
    return {f"x{w:g}": {"regret": r["friction_cost"] + w * r["fraud_loss"],
                        "regret_over_approve_all": (r["friction_cost"] + w * r["fraud_loss"]) / (w * r["approve_all_loss"])}
            for w in PREVALENCE_WEIGHTS}


def reliability(y: np.ndarray, p: np.ndarray) -> dict[str, list[float]]:
    """Per-bin sums (log-spaced bins; fraud is rare), so seeds can be pooled before dividing."""
    b = np.clip(np.searchsorted(RELIABILITY_EDGES, p, side="right") - 1, 0, len(RELIABILITY_EDGES) - 2)
    nb = len(RELIABILITY_EDGES) - 1
    return {"n": np.bincount(b, minlength=nb).tolist(), "sum_p": np.bincount(b, p, nb).tolist(),
            "sum_y": np.bincount(b, y, nb).tolist()}


def summarize(y: np.ndarray, p: np.ndarray, amount: np.ndarray, k: float = 1.0) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "recall@0.1%fpr": recall_at_fpr(y, p, 0.001),
        "recall@0.5%fpr": recall_at_fpr(y, p, 0.005),
        "ece": ece(y, p),
        "mean_p_vs_rate": float(p.mean() / y.mean()),
        **net_dollar_regret(y, p, amount, k),
    }
