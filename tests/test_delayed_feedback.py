import numpy as np

from ring_sentinel.models.delayed_feedback import dfm_grad_hess, lynden_bell_cdf, maturity
from ring_sentinel.sim.generator import DAY, chargeback_delays


def _loss(f, y, F):
    q = F / (1 + np.exp(-f))
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def test_grad_hess_match_finite_differences():
    rng = np.random.default_rng(0)
    f, y, F = rng.normal(0, 2, 200), rng.integers(0, 2, 200), rng.uniform(0.05, 1, 200)
    g, h = dfm_grad_hess(f, y, F)
    eps = 1e-5
    g_num = (_loss(f + eps, y, F) - _loss(f - eps, y, F)) / (2 * eps)
    h_num = (_loss(f + eps, y, F) - 2 * _loss(f, y, F) + _loss(f - eps, y, F)) / eps**2
    assert np.allclose(g, g_num, atol=1e-6)
    assert np.allclose(h, np.maximum(h_num, 1e-6), atol=1e-4)


def test_reduces_to_bce_when_mature():
    f, y = np.linspace(-4, 4, 9), np.array([0, 1] * 4 + [0])
    g, h = dfm_grad_hess(f, y, np.ones(9))
    p = 1 / (1 + np.exp(-f))
    assert np.allclose(g, p - y) and np.allclose(h, p * (1 - p))


def test_lynden_bell_recovers_truncated_delay_cdf():
    rng = np.random.default_rng(42)
    t = rng.uniform(0, 60 * DAY, 20_000)
    d = chargeback_delays(rng, len(t))
    T = 60 * DAY
    seen = t + d <= T  # right truncation: only matured chargebacks are visible
    grid, F = lynden_bell_cdf(d[seen], (T - t)[seen])
    x = np.array([18, 22, 25, 30, 35, 40]) * DAY
    true = (d[:, None] <= x).mean(0)
    naive = (d[seen][:, None] <= x).mean(0)  # ignoring truncation over-weights short delays
    est = maturity(x, grid, F)
    assert np.abs(est - true).max() < 0.03, (est, true)
    assert np.abs(naive - true).max() > 0.05
