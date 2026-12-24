# RingSentinel — Graph-Based Fraud Detection Under Delayed Feedback

[![tests](https://github.com/punkgate/ring-sentinel/actions/workflows/tests.yml/badge.svg)](https://github.com/punkgate/ring-sentinel/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A research prototype that detects payment-fraud rings from a **strictly point-in-time temporal graph**. It trains a gradient-boosted classifier with a **delayed-feedback loss** that accounts for chargebacks arriving 14–45 days after the transaction.

It is evaluated with:
- a leakage-proof temporal protocol;
- 10 independent simulated worlds;
- paired statistics;
- a cost-sensitive decision policy;
- 14 adversarial evasion scenarios.

> **Scope.** All data is **synthetic**, produced by the included simulator. This is not a production system and has not been deployed anywhere. It is not affiliated with any payment company and uses no proprietary data. The results describe the behaviour of methods inside the simulated world documented in [DESIGN.md](DESIGN.md).

---

## Contents
[Problem](#the-problem-delayed-and-censored-labels) · [Approach](#approach) · [Architecture](#architecture) · [Protocol](#temporal-experimental-protocol) · [Results](#results-10-evaluation-seeds) · [Statistics](#paired-comparisons-and-statistical-evidence) · [Calibration](#calibration) · [Economics](#economic-regret) · [Adversarial](#adversarial-robustness) · [Latency](#latency) · [Install & reproduce](#installation) · [Limitations](#limitations-and-future-work) · [References](#references)

---

## The problem: delayed and censored labels

The fraud label is the chargeback, and it arrives weeks after the payment. Here the delay D follows a LogNormal(ln 25 d, 0.35) distribution, truncated to [14, 45] days. At any training cutoff T, the label a model can see is

```
y_obs(T) = y_true · 1[t + D ≤ T]
```

so **every recent fraud looks legitimate**. In this simulator, on average only **974 of 1,846** frauds in the final 55-day training window are visible at deploy time.

### Why conventional classifiers struggle

| Failure mode | What happens |
|---|---|
| **Naive training on y_obs** | The model learns "recent ⇒ legit". Graph features make this *worse*: they can tell which rows are too recent to have a chargeback. On training rows under 14 days old, the graph model predicts 0.32% fraud against a true 2.24%. |
| **Waiting for labels to mature** | It is unbiased, but it discards the newest 45 days. With a 55-day window that leaves only 10 days of training data. |
| **Leaky features** | Future edges, future labels and calendar proxies inflate offline metrics. An uncapped `merchant_age` correlated **r = 0.985** with time in an early version (see [DESIGN.md §2](DESIGN.md)). |
| **Evaluating on ranking alone** | PR-AUC can rise while dollar losses rise, because decisions depend on *calibrated* probabilities. |

## Approach

1. **Causal temporal-graph features.** A single-pass state tracker over users, cards, devices, IP subnets and merchants computes 86 features:
   - windowed counts, amounts and distinct counterparties (1h / 24h / 7d / 30d);
   - decayed degree;
   - component growth;
   - 1- and 2-hop risk from **matured** chargebacks.

   Each event's features are frozen *before* the event updates the state. Labels enter only as arrival events at chargeback time.
2. **Label-maturity curve F(Δ).** Observed chargeback delays are *right-truncated*, so F is estimated with the **Lynden-Bell** reverse-time Kaplan–Meier estimator rather than ordinary Kaplan–Meier.
3. **Delayed-feedback loss** (Chapelle, 2014) as a LightGBM custom objective, with p = σ(f) and F = F(T − t):

   ```
   L = −[ y_obs · log(p·F) + (1 − y_obs) · log(1 − p·F) ]
   ```

   The gradient and Hessian are closed-form and checked by finite differences. The loss reduces exactly to BCE when F ≡ 1.
4. **Validation-only decision layer:** a Platt calibrator and a cost-sensitive threshold multiplier k, both fit on a *mature* validation window.
5. **Evaluation harness:**
   - multi-seed paired statistics;
   - calibration;
   - net dollar regret;
   - 14 evasion scenarios;
   - a streaming scorer that reproduces batch scores exactly.

## Architecture

```mermaid
flowchart LR
    subgraph SIM["Synthetic world (sim/generator.py)"]
        EV["Payment events<br/>users · cards · devices · subnets · merchants"]
        CB["Chargeback stream<br/>delay 14–45 d"]
    end
    subgraph FE["Point-in-time features (features/temporal_graph.py)"]
        ST["TemporalGraphState<br/>score-then-update"]
    end
    subgraph TR["Training (models/)"]
        LB["Lynden-Bell F(Δ)"]
        DFM["LightGBM + delayed-feedback loss"]
        SEL["Validation: grid · Platt · k"]
    end
    subgraph OUT["Evaluation & serving"]
        EVAL["Test: PR-AUC · recall@FPR · ECE · $ regret"]
        ADV["14 evasion scenarios"]
        SRV["StreamingScorer<br/>p50 0.35 ms"]
    end
    EV --> ST
    CB -- "applied only when c < t" --> ST
    ST --> DFM
    CB --> LB --> DFM --> SEL --> EVAL
    SEL --> ADV
    SEL --> SRV
    ST -. same code path .-> SRV
```

| Module | Responsibility |
|---|---|
| `sim/generator.py` | Deterministic simulator. Legitimate traffic includes hard negatives: new accounts, shared household devices, new merchants, micro-purchase bursts and friendly fraud. Three fraud topologies: card testing, mule rings, sleeper collusion. |
| `features/temporal_graph.py` | `TemporalGraphState`, the causal feature engine shared by batch and streaming. Supports bit-exact resume from a snapshot. |
| `models/delayed_feedback.py` | Lynden-Bell estimator, maturity lookup, delayed-feedback gradient and Hessian. |
| `models/train.py` | Model specs, temporal windows, grid selection, Platt calibration, threshold k, final refit. |
| `eval/metrics.py` · `eval/stress.py` | Metrics and cost model · evasion scenarios and evaluation. |
| `serve/scorer.py` | Stateful one-event-at-a-time scorer and latency benchmark. |
| `experiment.py` · `report.py` | Parallel multi-seed orchestration · statistics, markdown and figures. |

## Models compared

| Name | Features | Labels / loss |
|---|---|---|
| **P** | all 86 graph + tabular | y_obs with the **delayed-feedback loss** |
| **B2-naive** | all 86 | y_obs, binary cross-entropy |
| **B2-matured** | all 86 | only labels ≥ 45 days old (final), BCE |
| **B1** | 23 tabular (amount, hour, user/card velocity, decayed degree, capped age) | y_obs, BCE |
| **Oracle** | all 86 | true labels: an upper bound, not deployable |

Every model uses the same LightGBM settings: 300 rounds, learning rate 0.05, `deterministic=True`. Each picks its own configuration from the same 4-point grid on validation.

## Temporal experimental protocol

| Window (days) | Role | Labels used |
|---|---|---|
| 0–30 | feature-state warm-up only | — |
| 30–85 | backtest training (deploy at day 85) | as observed on day 85 |
| 85–95 | **validation**: hyperparameters, Platt, k | as observed on day 140, **fully mature** |
| 85–140 | final training (deploy at day 140) | as observed on day 140 |
| 140–170 | **test**, used once after selection | true labels |

- **No future information enters training, validation or test.** Features are point-in-time, proven by `tests/test_no_leakage.py`. `select_and_fit` raises an error if it receives any event from the test period.
- **Equal windows.** Both training windows are 55 days, so the backtest and final models see the same label-age mix. This is what makes the validation calibrator transferable.
- **Seeds.** Seed **42** was used to develop the protocol and is **excluded**. Seeds **43–52** were run once, after the protocol was frozen. Each seed is a fresh simulated world of 225,000 events over 170 days.

## Results (10 evaluation seeds)

Clean test set, about 45,000 events and 729 frauds per seed. Values are means with 95% t-intervals across seeds.

| Model | PR-AUC | Recall @ 0.1% FPR | Recall @ 0.5% FPR | ECE | Net $ regret |
|---|---:|---:|---:|---:|---:|
| **P: graph + delayed-feedback loss** | **0.888** [0.867, 0.908] | **0.880** | **0.881** | **0.0021** | **$9.1k** [7.9k, 10.3k] |
| B2-naive: graph, naive labels | 0.877 [0.852, 0.901] | 0.858 | 0.878 | 0.0051 | $18.0k [10.4k, 25.5k] |
| B2-matured: graph, matured labels | 0.883 [0.860, 0.907] | 0.867 | 0.878 | 0.0119 | $68.8k [20.7k, 116.8k] |
| B1: tabular, naive labels | 0.777 [0.744, 0.809] | 0.557 | 0.779 | 0.0101 | $47.3k [37.5k, 57.2k] |
| *Oracle: graph, true labels* | *0.889* | *0.881* | *0.882* | *0.0010* | *$8.0k* |

![Multi-seed results](reports/figures/fig_multiseed_ci.png)

## Paired comparisons and statistical evidence

The table shows differences P − baseline within the same seed (n = 10). It reports wins, an exact two-sided sign test, and a one-sample t-test Holm-adjusted over all 15 comparisons. Full table: [`reports/results.md`](reports/results.md).

| vs | Metric | Δ mean [95% CI] | Wins | Sign p | Holm t p |
|---|---|---:|---:|---:|---:|
| B2-naive | PR-AUC | +0.011 [+0.005, +0.017] | 10/10 | 0.002 | 0.027 |
| B2-naive | ECE | −0.0030 [−0.0049, −0.0011] | 10/10 | 0.002 | 0.049 |
| B2-naive | Net $ regret | −$8.8k [−15.6k, −2.1k] | 10/10 | 0.002 | 0.100 |
| B2-naive | Recall @ 0.5% FPR | +0.003 [−0.002, +0.008] | 6/10 | 0.125 | 0.283 |
| B2-matured | PR-AUC | +0.004 [−0.001, +0.009] | 6/10 | 0.754 | 0.212 |
| B2-matured | ECE | −0.0098 [−0.0137, −0.0059] | 10/10 | 0.002 | 0.003 |
| B1 | PR-AUC | +0.111 [+0.090, +0.132] | 10/10 | 0.002 | < 0.001 |

**What the evidence supports**
- P ranks slightly but consistently better than B2-naive: higher PR-AUC on all 10 seeds, a +0.011 average gain.
- P is better calibrated than both graph baselines.
- P is much better than the tabular model on every metric.

**What it does not support**
- Any ranking advantage over B2-matured.
- A recall gain at 0.5% FPR.
- A regret gain that survives multiple-comparison correction. The sign test is unadjusted p = 0.002; the Holm-adjusted t-test is p = 0.10.

P is within 0.001 PR-AUC of the oracle.

![Paired differences](reports/figures/fig_paired_differences.png)

## Calibration

Test-set ECE before and after Platt scaling (the calibrator is fit on validation only):

| Model | Raw | Calibrated |
|---|---:|---:|
| P | **0.0014** | 0.0021 |
| B2-naive | 0.0089 | 0.0051 |
| B2-matured | 0.0029 | 0.0119 |
| B1 | 0.0068 | 0.0101 |
| Oracle | 0.0013 | 0.0010 |

The delayed-feedback model is already well calibrated before any post-hoc step. Platt scaling on a 10-day validation window (about 311 frauds) only helps the most biased model, B2-naive. It adds estimation noise to the others.

![Calibration](reports/figures/fig_calibration.png)

## Economic regret

Each wrongly declined legitimate payment costs **$5 + 10% of the amount**. Each approved fraud costs **the amount + a $15 dispute fee**. The policy declines when p·c_fn > k·(1 − p)·c_fp. Regret is measured against perfect foresight, which costs $0; approving every payment costs **$234.9k** per seed.

| Model | Raw p, Bayes (k = 1) | Calibrated, k = 1 | **Deployed: calibrated, validation k** | Deployed breakdown: false declines / approved fraud |
|---|---:|---:|---:|---|
| P | **$8.3k** | $9.3k | **$9.1k** | $2.0k (70) / $7.2k (85) |
| B2-naive | $36.9k | $14.9k | $18.0k | $10.3k (474) / $7.6k (85) |
| B2-matured | $28.0k | $16.8k | $68.8k | $62.7k (3,181) / $6.0k (79) |
| B1 | $33.2k | $51.5k | $47.3k | $35.3k (1,046) / $12.0k (106) |
| Oracle | $7.8k | $8.1k | $8.0k | $0.8k (31) / $7.1k (86) |

**Why B2-naive loses more money than B1 despite a higher PR-AUC.** Using raw scores, B2-naive loses $36.9k against B1's $33.2k:
- Censored labels make both naive models under-predict, and the graph model more so. Its mean p on test is 0.0072 against a true rate of 0.0161; B1's is 0.0093.
- The graph model's scores therefore fall below the decline threshold, and it approves 205 frauds worth $36.4k.
- B1 also misses 205 frauds, but smaller ones.
- Fixing the labels fixes the dollars. The delayed-feedback loss avoids the bias during training, and validation calibration repairs most of it after the fact.

**The deployed policy is not always the best one.** k and Platt are fit only on 10 validation days. For P the untuned Bayes rule is cheaper ($8.3k vs $9.1k). For B2-matured the validation-tuned k causes 3,181 false declines. These were **not** corrected after seeing the test results: doing so would tune on the test set.

![Regret decomposition](reports/figures/fig_regret_decomposition.png)
![Prevalence and amount sensitivity](reports/figures/fig_economic_sensitivity.png)

## Adversarial robustness

The models are frozen and no model is tuned on any scenario. The attackers change only their own test-period transactions.

| Scenario | P | B2-naive | B2-matured | B1 |
|---|---:|---:|---:|---:|
| clean (PR-AUC) | 0.888 | 0.877 | 0.883 | 0.777 |
| 100% device rotation | 0.869 (−0.019) | 0.823 (−0.053) | 0.864 (−0.020) | 0.777 (±0) |
| split under $100 (regret) | $22.8k | $32.6k | $69.1k | $271.8k |
| timing stretch ×5 *(unseen)* | 0.838 (−0.049) | 0.810 (−0.067) | 0.832 (−0.051) | 0.474 (−0.303) |
| fresh card + subnet per txn *(unseen)* | 0.858 (−0.030) | 0.825 (−0.052) | 0.804 (−0.079) | 0.213 (−0.564) |
| **merchant spreading** *(unseen)* | **0.613 (−0.274)** | 0.541 (−0.336) | 0.603 (−0.280) | **0.777 (±0)** |
| all unseen + rotation + splitting | 0.335 | 0.348 | 0.270 | 0.276 |

- **Device rotation.** P and B2-matured degrade the least; B2-naive degrades about 2.8× more.
- **Amount splitting** *raises* per-row PR-AUC for the graph models, because the pieces form velocity bursts and each piece counts as a positive row. Dollar regret is the honest measure here.
- **Main weakness.** When attackers spread across ordinary merchants instead of cash-out and shell merchants, every graph model loses 0.27–0.34 PR-AUC. The tabular baseline becomes the best model in that scenario.
- **Combined attack.** All models collapse and none is reliably best.

![Adversarial curves](reports/figures/fig_adversarial_curves.png)
![Adversarial deltas](reports/figures/fig_adversarial_delta.png)

## Latency

The proposed model scores one event at a time: point-in-time feature read, LightGBM inference, then state update. Measured on a single thread over 5,000 test events (seed 43), after the experiment, on an Intel Core i5-12450HX laptop running Windows 11 and Python 3.12.5.

| Stage | p50 | p95 | p99 |
|---|---:|---:|---:|
| Feature read + state update | 0.19 ms | 0.81 ms | 2.14 ms |
| LightGBM inference | 0.15 ms | 0.24 ms | 0.38 ms |
| **Total** | **0.35 ms** | **1.02 ms** | **2.38 ms** |

Streaming and batch probabilities are identical (max |Δp| = 0), so the training and serving paths agree exactly. This is pure Python feature code on one machine, not a production benchmark.

## Installation

Requires Python ≥ 3.10.

```bash
git clone https://github.com/punkgate/ring-sentinel.git
cd ring-sentinel
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[models,dev]"
```

Core dependencies: numpy, pandas, scipy, pyarrow. The `models` extra adds scikit-learn, LightGBM and matplotlib; `dev` adds pytest.

## Reproduction

```bash
# Full study: seeds 43–52, 5 worker processes. About 20 min on an 8-core / 12-thread laptop CPU.
python -m ring_sentinel experiment

# Re-render reports/results.md and reports/figures/ from reports/results.json (seconds)
python -m ring_sentinel report

# The development seed alone, written to a separate folder (about 4 min)
python -m ring_sentinel experiment --seeds 42 --jobs 1 --out reports/dev_seed_42
```

Outputs:

| File | Contents |
|---|---|
| [`reports/results.json`](reports/results.json) | full configuration, per-seed raw results and aggregated statistics |
| [`reports/results.md`](reports/results.md) | every table |
| [`reports/figures/`](reports/figures) | all figures |

**Determinism.** Each seed is bit-reproducible: the simulator uses only `numpy.default_rng(seed)`, and LightGBM runs with `deterministic=True`, `force_row_wise=True` and a fixed thread count. Seed 43 was re-run in a fresh virtual environment with *newer* library versions (numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1). The re-run gave identical model selections, threshold decisions and dollar figures, and agreed on every other metric to within 6 × 10⁻⁸ (floating-point rounding). Latency will differ by machine.

The published run used Python 3.12.5, numpy 2.1.1, pandas 2.3.2, SciPy 1.14.1, scikit-learn 1.5.2, LightGBM 4.7.0, PyArrow 25.0.1 and matplotlib 3.10.8. It ran on an Intel Core i5-12450HX (8 cores / 12 threads, Windows 11) and took 1,171 s for 10 seeds.

Utility commands: `python -m ring_sentinel sim` writes a simulated event log to `data/events.parquet`, and `python -m ring_sentinel features` computes its point-in-time features.

## Testing

```bash
pytest -q        # 32 tests, ~15 s
```

| Test file | What it proves |
|---|---|
| `test_no_leakage.py` | Features at t ≤ t₀ are bit-identical when the future is randomized, deleted, or injected with an instantly labelled ring, and when immature labels are flipped. Includes a non-vacuity check. |
| `test_delayed_feedback.py` | Gradient and Hessian match finite differences; the loss reduces to BCE; Lynden-Bell recovers the truncated delay CDF where the naive empirical CDF fails. |
| `test_eval_and_serve.py` | Metric edge cases; every evasion scenario touches only future attacker rows; snapshot-resume equals full recompute; streaming equals batch; selection refuses test-period data; Platt recovers a known miscalibration. |
| `test_generator.py` | Determinism, fraud topologies, delay bounds and label censoring. |

## Limitations and future work

**Limitations**
- **Synthetic data only.** There is one generator, no drift between train and test, and every fraud is eventually charged back. Absolute numbers do not transfer to real payment systems.
- **Between-seed intervals only.** The confidence intervals capture variability *across seeds*, not within-seed sampling uncertainty. Fraud is clustered in campaigns, so a naive row-level bootstrap would be misleading and is not reported.
- **Fixed attackers.** The evasion scenarios are hand-designed and non-adaptive.
- **Merchant spreading** exposes a substantial weakness shared by every graph model.
- **Window-dependent baseline.** B2-matured's results depend on the 55-day training-window choice.
- **Deployed policy is not always optimal.** The validation window is small (about 311 frauds), which makes Platt scaling and the threshold k noisy.
- **Small search.** The hyperparameter grid has 4 points, and P's ranking gain over B2-naive is small in absolute terms (+0.011 PR-AUC).
- **Test set untouched during development.** It was never used for model selection. Seed 42, whose test results did shape the protocol, is excluded from all statistics.

**Future work**
- Adaptive attackers that optimize against the deployed model.
- Merchant-agnostic ring features, to close the merchant-spreading gap.
- Longer simulations, so validation windows contain more fraud campaigns.
- Campaign-level block bootstrap for within-seed uncertainty.
- Partial chargeback reporting (a mixture-cure delay model).
- Drifting fraud mixes.
- A learned temporal graph encoder as an additional ablation.

## Technology stack

Python · NumPy · pandas · SciPy · PyArrow · LightGBM (custom objective) · scikit-learn · matplotlib · pytest · GitHub Actions

## References

- O. Chapelle. *Modeling Delayed Feedback in Display Advertising.* KDD 2014.
- D. Lynden-Bell. *A method of allowing for known observational selection in small samples applied to 3CR quasars.* MNRAS 155, 1971.
- J. Platt. *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* Advances in Large Margin Classifiers, 1999.
- S. Holm. *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics 6, 1979.
- G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.

To cite this repository:

```bibtex
@software{ringsentinel2026,
  title  = {RingSentinel: Graph-Based Fraud Detection Under Delayed Feedback},
  author = {punkgate},
  year   = {2026},
  url    = {https://github.com/punkgate/ring-sentinel}
}
```

## License

[MIT](LICENSE)
