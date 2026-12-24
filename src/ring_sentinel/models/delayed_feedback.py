"""Delayed-feedback learning: label-maturity curve F(Δ) and the matching GBDT objective."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


def lynden_bell_cdf(delays: np.ndarray, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Delay CDF from right-truncated data (reverse-time Kaplan-Meier, Lynden-Bell 1971).

    At cutoff T we only see chargebacks with delay d_j <= w_j = T - t_j, so observed delays are
    right-*truncated* (unobserved fraud is invisible, not censored). With observed delays s_1 < ... < s_k,
        F(x) = prod_{s_i > x} (1 - 1/R_i),   R_i = #{j : d_j <= s_i <= w_j}.
    Returns (grid, F) with F evaluated at the grid points; F(grid[-1]) = 1.
    """
    if np.any(delays > windows) or np.any(delays < 0):
        raise ValueError("observed delay must lie in [0, its truncation window]")
    s = np.sort(delays)
    R = np.searchsorted(s, s, side="right") - np.searchsorted(np.sort(windows), s, side="left")
    # F at s_i = product over later points; the last point has F = 1 by construction.
    factors = 1.0 - 1.0 / R
    F = np.append(np.cumprod(factors[::-1])[::-1][1:], 1.0)
    return s, F


def maturity(delta: np.ndarray, grid: np.ndarray, F: np.ndarray) -> np.ndarray:
    """P(chargeback has arrived | fraud, age delta): right-continuous step function, 0 before grid[0]."""
    idx = np.searchsorted(grid, delta, side="right") - 1
    return np.where(idx >= 0, F[np.clip(idx, 0, None)], 0.0)


def dfm_grad_hess(raw: np.ndarray, y_obs: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient/Hessian in raw score f of L = -[y log(pF) + (1-y) log(1-pF)], p = sigmoid(f).

    Reduces to binary cross-entropy when F = 1. The y=0 branch is non-convex in f, so its
    Hessian is clipped at 1e-6 (Newton step becomes a damped gradient step where curvature < 0).
    """
    p = 1.0 / (1.0 + np.exp(-raw))
    s = p * (1.0 - p)
    q = 1.0 - F * p
    g = np.where(y_obs == 1, p - 1.0, F * s / q)
    h = np.where(y_obs == 1, s, F * s * ((1.0 - 2.0 * p) * q + F * s) / q**2)
    return g, np.maximum(h, 1e-6)


def dfm_objective(F: np.ndarray) -> Callable:
    """LightGBM custom objective closed over per-row maturity F (aligned with the training rows)."""
    def obj(preds: np.ndarray, data) -> tuple[np.ndarray, np.ndarray]:
        return dfm_grad_hess(preds, data.get_label(), F)
    return obj
