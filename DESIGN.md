# RingSentinel — design and methodology

> **Scope.** This is a research prototype evaluated only on **synthetic data** from the included simulator. It has not been deployed in any production or payment infrastructure, it is not affiliated with any payment company, and it uses no proprietary data.

## Reproduce
```
pip install -e ".[models,dev]"                 # models extra includes lightgbm, scikit-learn, matplotlib
pytest -q                                       # 32 tests, ~15 s
python -m ring_sentinel experiment              # seeds 43-52, 5 processes: ~20 min on a 12-core CPU
python -m ring_sentinel report                  # re-render figures + results.md from reports/results.json
python -m ring_sentinel experiment --seeds 42 --jobs 1 --out reports/dev_seed_42   # dev seed alone, ~4 min; keeps reports/ intact
```
Outputs go to `reports/results.json` (config, per-seed raw results, aggregated summary), `reports/results.md` and `reports/figures/*.png`. Every metric is bit-reproducible for a given seed: the simulator uses only `default_rng(seed)`, and LightGBM runs with `seed=42`, `deterministic=True`, `force_row_wise=True` and `num_threads=2`. Seed 43 was re-run from a fresh virtual environment with newer libraries (numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1). Selected configurations, decisions and dollar figures were identical, and all other values agreed to within 6 × 10⁻⁸. Bit-exactness is therefore only guaranteed with the exact versions listed below. Latency varies by machine.

The published run used:
- Python 3.12.5, numpy 2.1.1, pandas 2.3.2, SciPy 1.14.1, scikit-learn 1.5.2, LightGBM 4.7.0, PyArrow 25.0.1, matplotlib 3.10.8.
- An Intel Core i5-12450HX (8 cores / 12 threads) on Windows 11.
- 1,171 s wall time for 10 seeds with 5 worker processes, about 563 s per seed under contention.

Seeds: **42 is the development seed**. Every protocol decision below was made while looking at it, so it is excluded from all reported statistics. **43–52 are the evaluation seeds**; they were run once, after the protocol was frozen.

## 1. Simulator (`sim/generator.py`)
The experiment uses 225k events over 170 days (the `simulate()` default is 160k over 120 days, at the same daily density). Days 0–30 only **warm up the feature state**. U = n/20 users, M = n/150 merchants.

**Legit traffic, including hard negatives:**
- 30% of users join mid-period, on new devices and cards.
- 20% of users share a household device and subnet.
- 20% of merchants launch mid-period with low traffic.
- Amounts are a mixture: 93% LogNormal(ln 35, 0.9), 3% big-ticket purchases LogNormal(ln 500, 0.6), and 4% micro-purchases of $0.5–5.
- Digital-goods micro bursts of 3–10 txns in minutes.
- 0.2% friendly-fraud chargebacks, which no feature can predict. These put a ceiling on the oracle.

| Type | Mechanism | Labeled fraud |
|---|---|---|
| A card testing | new account + stolen card, 10–40 txns of $0.5–3 at ~30 s gaps, then one $100–900 hit | all |
| B mule ring | 5–15 new accounts rotate 2–4 devices and 2–3 VPN subnets; warm-up of 2–5 small txns over 3–10 days, then a bust-out of 1–3 txns of $200–1500 within 24h to cash-out merchants | bust-out only (`B_warmup` = 0) |
| C sleeper collusion | 3–8 aged founder accounts on their home device, 4–12 txns of $100–480 to a new shell merchant, ~2 days apart | all |

**Chargeback delay.** D ~ LogNormal(ln 25 d, 0.35), truncated to [14, 45] d by inverse-CDF sampling: D = exp(μ + σΦ⁻¹(U)), with U ~ 𝒰(Φ(a), Φ(b)). The label visible at time T is y_obs(T) = y·𝟙[t + D ≤ T]. At deployment, on average **974 of 1,846 final-training frauds are observed** (10 seeds).

## 2. Causal state equations (`features/temporal_graph.py`)
`TemporalGraphState` processes events in (ts, event_id) order. Each event's features are read **before** that event updates the state. The same object is used by batch feature building and by the real-time scorer.

- **Windowed activity**, per entity e ∈ {user, card, device, ip_subnet, merchant} and w ∈ {1h, 24h, 7d, 30d}, over events strictly before i: cnt_w, amt_w (from prefix sums), and nuniq_w of the counterparty.
  The counterparty is: user→device, card→merchant, device/subnet/merchant→user. nuniq on device or subnet is the bipartite sharing velocity.
- **Decayed degree:** s_e(t) = s_e(τ⁻)·e^{−λ(t−τ⁻)}, with update s ← s + 1, λ = ln2 / 1 d.
- **Entity age:** min(t − first_seen(e), 30 d), or NaN when e is unseen.
- **Matured-fraud risk.** Labels enter only as arrival events at chargeback_ts c_j, applied iff c_j < t_i:
  r_e(t) = Σ_{j: c_j < t, e ∈ j} e^{−λ_r (t − c_j)}, with λ_r = ln2 / 30 d.
  The 2-hop risks are r²_u = Σ_{d ∈ N(u)} r_d and r²_d = Σ_{u ∈ N(d)} r_u.
- **Components:** insert-only union-find over user–card and user–device edges. size(C), and growth_24h(C) = |{v ∈ C : first_seen(v) > t − 24h}|.

**Leakage proof** (`tests/test_no_leakage.py`). Features at ts ≤ t₀ are bit-identical when the future is randomized, deleted, or injected with an instantly labeled ring, and when immature past labels are flipped. A non-vacuity test and a row-order test complete the set. `test_eval_and_serve.py` checks that streaming scores equal batch scores *exactly*.

### Found and fixed: the calendar-clock leak
The first run used uncapped ages. `merchant_age` then had **corr 0.985 with ts**: every long-lived entity's age is a clock. Together with censored labels, the naive model learned "recent = no chargeback yet". It predicted mean p / rate = 0.0002 on the test month, while still ranking well (PR-AUC 0.95, an easy simulator at the time).

No future data was used, so the point-in-time test could not catch this. The bias came from features that encode *absolute time*. The fix has two parts: ages are capped at 30 d, and the first 30 d are excluded from training, so the cap never binds on the calendar.

## 3. Shortcuts and their exact trade-offs
| Shortcut | Trade-off |
|---|---|
| Truncated decayed 2-hop risk instead of temporal PageRank | PPR is Σ_k α(1−α)^k Pᵏ r. This keeps only k ≤ 2 through the user–device graph, without normalization. Risk beyond 2 hops is lost; cost is O(deg) per event instead of O(E). |
| Insert-only union-find | Components never split, so size(C) is an upper bound on the windowed component size. It grows with history (r ≈ +0.15 with time; see 5.4); growth_24h is the stationary signal. |
| Subnets and merchants excluded from union-find | Carrier NAT and popular merchants would make one giant component. Subnet sharing is covered by ip_subnet_nuniq_user_w. |
| Every fraud is eventually charged back | Real chargeback rates are below 1, which adds a mixture term. Here F(Δ) is identifiable from matured data alone. |
| Unbounded per-entity history lists; 2-hop sets use all history | Memory is O(n), and old links still pass decayed risk. Fine at 225k events; trim to 30 d if n exceeds 10⁷. |
| Non-convex DFM Hessian clipped at 1e-6 | Where curvature < 0 (y_obs = 0, large p·F), the Newton leaf step becomes a damped gradient step. The gradient is exact (finite-difference test). |
| 4-point hyperparameter grid, fixed 300 rounds | A cheap search: 20 backtest fits per seed. A larger grid or early stopping on the mature validation window could change the baselines' ranking slightly. |
| Calibrator and k fit on the backtest model, applied to the refit | Valid only if both models share the score distribution. Equal 55-day windows make the censoring structure identical, but 10 validation days hold few campaigns. The fit is noisy and **hurts** three models (section 5.3). |
| Stress features resumed from a pickled day-140 state | Exact, not approximate: mutations touch only ts ≥ 140 d, and a test asserts bit-equality with a full recompute. |

## 4. Protocol (`models/train.py`, `experiment.py`)

| window (days) | role | labels |
|---|---|---|
| [0, 30) | feature-state warm-up only | — |
| [30, 85) | backtest training (deploy at 85) | y_obs(85) |
| [85, 95) | validation: hyperparameters, Platt, k | y_obs(140), **mature** (95 + 45 ≤ 140, asserted) |
| [85, 140) | final training (deploy at 140) | y_obs(140) |
| [140, 170) | test, touched once after selection | true labels |

- **No future information.** Features are point-in-time (section 2). Every label is the one observable at the stated time. `select_and_fit` raises if it receives any event at or after day 140 (tested), and the test window is sliced off before it is called.
- **Same-length windows (55 d).** The backtest and the final model see the same label-age mix. With a 110-day final window, the naive models' censoring bias shrinks and the backtest calibrator over-corrects. Dev seed 42 showed this as B1 predicting 2.3× the true rate.
- **Selection.** Per model, pick the max validation PR-AUC over `GRID`. Then Platt-scale on validation, σ(a·logit p + b). Then pick k ∈ `K_GRID` to minimize validation regret for the rule "decline iff p·c_fn > k·(1−p)·c_fp" (k = 1 is the Bayes rule for calibrated p). No test or adversarial data enters any choice.
- **Maturity curve.** Observed delays are **right-truncated**, not censored: an unobserved fraud is invisible. F is therefore the Lynden-Bell (reverse-time Kaplan–Meier) estimate, F(x) = Π_{s_i > x}(1 − 1/R_i), with R_i = #{j : d_j ≤ s_i ≤ T − t_j}. A test shows it recovers the true CDF within 0.03, while the naive empirical CDF is off by more than 0.05.
- **Loss** (Chapelle 2014), with p = σ(f) and F = F(T − t): L = −[y_obs·log(pF) + (1−y_obs)·log(1 − pF)].
  - Gradient: g = p − 1 if y_obs = 1, else F p(1−p)/(1 − pF).
  - Hessian: h = p(1−p) if y_obs = 1, else F s[(1−2p)(1−pF) + F s]/(1−pF)², where s = p(1−p).
  - F ≡ 1 gives exactly BCE (tested). The init score is logit(Σ y_obs / Σ F).
- **Statistics.** Each seed is an independent simulated world: n = 10 for every interval. We report the mean, the sample SD, and a 95% t-interval. For proposed-vs-baseline comparisons we use paired per-seed differences with:
  - win counts;
  - an exact two-sided sign test;
  - a one-sample t-test, Holm-adjusted over 15 comparisons.
  Within-test sampling error is not added. With 10 seeds, the smallest attainable two-sided sign-test p is 0.002.

## 5. Results (10 evaluation seeds; full tables in `reports/results.md`)

### 5.1 Clean test set (≈ 45k events, ≈ 729 fraud per seed)
| model | PR-AUC | R@0.1%FPR | R@0.5%FPR | ECE | net $ regret (deployed policy) |
|---|---|---|---|---|---|
| **P graph + delayed-feedback** | **0.888** [0.867, 0.908] | **0.880** [0.859, 0.901] | 0.881 [0.860, 0.902] | **0.0021** | **$9.1k** [7.9, 10.3] |
| B2 graph, naive labels | 0.877 [0.852, 0.901] | 0.858 [0.830, 0.885] | 0.878 [0.855, 0.900] | 0.0051 | $18.0k [10.4, 25.5] |
| B2 graph, matured only | 0.883 [0.860, 0.907] | 0.867 [0.838, 0.895] | 0.878 [0.856, 0.901] | 0.0119 | $68.8k [20.7, 116.8] |
| B1 tabular, naive labels | 0.777 [0.744, 0.809] | 0.557 [0.509, 0.606] | 0.779 [0.748, 0.810] | 0.0101 | $47.3k [37.5, 57.2] |
| Oracle (not deployable) | 0.889 | 0.881 | 0.882 | 0.0010 | $8.0k |

**Does P consistently beat the two graph baselines?** These are paired differences P − baseline:
- **vs graph + naive labels:**
  - PR-AUC +0.011 [+0.005, +0.017], 10/10 seeds, Holm-adjusted t p = 0.027.
  - ECE −0.003, 10/10, Holm p = 0.049.
  - Regret −$8.8k [−15.6k, −2.1k], 10/10 (sign p = 0.002 unadjusted; Holm-adjusted t p = 0.10, because the regret differences are skewed).
  - Recall @ 0.5% FPR: +0.003, 6/10. **Not established.**
- **vs graph + matured only:**
  - PR-AUC +0.004, 6/10. **Not established.**
  - Recall @ 0.1% FPR +0.013 [+0.003, +0.024], 9/10; Holm p = 0.10, so suggestive only.
  - ECE −0.010, 10/10, Holm p = 0.003.
  - Regret −$59.6k, 9/10. **Most of this comes from the matured baseline's poor validation calibration (5.3), not from ranking.**
- **vs tabular:** better on every metric, 10/10, Holm p ≤ 0.016.
- **Conclusion.** The evidence supports "P ranks slightly but consistently better than graph + naive labels and is better calibrated than both graph baselines". It does **not** support a ranking (PR-AUC) advantage over the matured-only baseline. P sits within 0.001 PR-AUC of the oracle.

### 5.2 Adversarial validation (models frozen; no tuning on any scenario)
- **Device rotation** (25/50/100% of attacker txns on a fresh device). PR-AUC drops by −0.019 for P, −0.053 for graph + naive and −0.020 for matured-only at 100%. B1 is unchanged, since it uses no device features. P's regret rises from $9.1k to $15.6k.
- **Amount splitting** ($500/$300/$200/$100). Per-row PR-AUC *rises* for the graph models (+0.02 to +0.08): the pieces form velocity bursts, and each split row counts as a positive. This is a metric artifact, so dollar regret is the honest measure. At $100 regret rises 2.5× for P ($9.1k → $22.8k). B1 collapses: PR-AUC 0.32, regret $272k.
- **Combinations** behave as the sum of their parts.
- **Unseen patterns:**
  - Timing stretch ×5: P −0.049, naive −0.067; B1 −0.30.
  - Identity churn (fresh card + subnet per txn): P −0.030, naive −0.052, matured −0.079; B1 −0.56.
  - **Merchant spread** (attackers stop using cash-out and shell merchants): every graph model loses 0.27–0.34 PR-AUC, and regret reaches about $90k for P. B1 is unaffected and becomes the best model (0.777 vs 0.613). The graph models lean heavily on merchant-side signals.
  - **All unseen + rotation + splitting:** every model collapses to PR-AUC 0.27–0.40, and **no deployable model is reliably best**. Graph + naive has the lowest regret ($85.5k vs P $105.5k).
- **Summary.** Under rotation and timing stretch, P and matured-only degrade equally and least (their differences are within the CIs). Graph + naive degrades 2.8× more under full rotation and 1.4× more under the timing stretch. Under identity churn, P degrades least. All graph models share the merchant-side blind spot. None of these attacks adapt to the model.

### 5.3 Economic audit
Deployed-policy regret on the clean test set, split into false declines and approved fraud (mean $ per seed, counts in brackets):

| model | false declines | approved fraud | net |
|---|---|---|---|
| P | $2.0k (70) | $7.2k (85) | $9.1k |
| B2 naive | $10.3k (474) | $7.6k (85) | $18.0k |
| B2 matured | $62.7k (3,181) | $6.0k (79) | $68.8k |
| B1 | $35.3k (1,046) | $12.0k (106) | $47.3k |

- **Why graph + naive loses more than tabular + naive despite better PR-AUC** (raw scores, Bayes rule: $36.9k vs $33.2k). The decision rule turns probability into dollars, so it rewards calibration, not ranking. Censored labels make every naive model under-predict, and the graph model does it *more*:
  - In-sample, on its own training rows less than 14 days old, it predicts 0.32% against a true rate of 2.24% (B1: 0.75%). It can tell which rows are "too recent to have a chargeback".
  - Weak calendar proxies remain: insert-only component sizes (r = +0.15 with time), pair counts (+0.09) and merchant risk (+0.07).
  - On the test month its mean p is 0.0072 against a true rate of 0.0161; B1's is 0.0093.
  - Its scores fall below the decline threshold, so it approves 205 frauds ($36.4k) while declining only 13 legit customers. B1 misses the same number of frauds but spreads its scores enough to catch the large ones.
  - The fix is label handling, not features. Validation Platt scaling cuts graph + naive regret from $36.9k to $14.9k; the DFM avoids the bias in training (raw regret $8.3k).
- **Thresholds come from validation only.** k and Platt are fit on [85, 95). The policy comparison exposes their cost:
  - For P, the raw Bayes policy is best ($8.3k vs $9.1k deployed). Its raw ECE (0.0014) beats its validation-calibrated ECE (0.0021); the DFM is already calibrated, and Platt adds estimation noise.
  - For matured-only, the validation-tuned k (mean 0.52) causes 3,181 false declines: 10 validation days with about 311 frauds from a handful of campaigns is too little to tune a threshold. This was not corrected after seeing test results, because doing so would tune on the test set.
- **By amount.** P's regret concentrates in $10–500 approved fraud. B1's comes from false declines at $100–500, and matured-only's from false declines in every bucket.
- **By prevalence.** With fraud re-weighted ×0.25…×4 and decisions fixed, P has the lowest regret / approve-all loss of the deployable models at every level (0.067 → 0.035; oracle 0.046 → 0.034). The matured-only and B1 policies are fragile when fraud is rarer than at validation (ratio > 1 at ×0.25 for matured-only, so it is worse than approving everything).

### 5.4 Calibration
Test ECE, raw → validation-calibrated:

| model | raw | calibrated |
|---|---|---|
| P | 0.0014 | 0.0021 |
| B2 naive | 0.0089 | 0.0051 |
| B2 matured | 0.0029 | 0.0119 |
| B1 | 0.0068 | 0.0101 |
| oracle | 0.0013 | 0.0010 |

Platt scaling on 10 mature validation days helps only the most biased model (graph + naive). See `fig_calibration.png`.

## 6. Serving (`serve/scorer.py`)
`StreamingScorer` keeps one `TemporalGraphState`: chargebacks go in via `on_chargeback`, transactions via `score`. Latency was measured on seed 43, single-threaded, after the experiment (no other load), over 5,000 test events. Total p50 / p95 / p99 = 0.35 / 1.02 / 2.38 ms: feature update 0.19 / 0.81 / 2.14 ms, LightGBM inference 0.15 / 0.24 / 0.38 ms. Streaming and batch probabilities match exactly (max |Δp| = 0).

## 7. Methodology history and limitations
- **Decisions made on the development seed 42**, in order:
  1. Cap ages and exclude a 30-day warm-up (calendar leak).
  2. Add hard negatives (the oracle was at PR-AUC 1.0).
  3. Validation on mature labels with a backtest model.
  4. Equal 55-day training windows (calibrator transfer).
  5. Freeze the protocol. Seeds 43–52 were then run once.
  Fixes 1–2 predate the multi-seed phase; fixes 3–4 were motivated by seed 42's test results, which is why seed 42 is excluded.
- **The test set was not used for model selection.** Hyperparameters, the Platt calibrator and k come only from the validation window [85, 95), and `select_and_fit` rejects any test-period event. On the evaluation seeds, test results were computed once, after the protocol was frozen, and no fix was applied afterwards.
- **Between-seed intervals only.** The confidence intervals capture variability across seeds (simulated worlds, n = 10), not within-seed sampling uncertainty of the test metrics.
- **Clustered fraud.** Fraud comes in campaigns (rings, card-testing bursts, collusion groups), so test rows are not independent. A naive row-level bootstrap would understate uncertainty and is therefore not reported. A campaign-level block bootstrap is future work.
- **Fixed attackers.** The evasion scenarios are hand-designed and non-adaptive. "Unseen" means unseen by the feature design, not adversarially optimized against the deployed model.
- **Merchant-spreading weakness.** When attackers spread across ordinary merchants, every graph model loses 0.27–0.34 PR-AUC, and the tabular baseline becomes the best model. This is a substantial weakness of the graph feature set, not a tuning artefact.
- **The deployed economic policy is not always optimal.** The validation-fit Platt + k policy is worse than the untuned Bayes rule for P ($9.1k vs $8.3k), B1 and matured-only (3,181 false declines). Ten validation days (≈ 311 fraud) are too few to tune a threshold reliably.
- **Window-dependent baseline.** With a fixed 55-day window, the matured-only baseline trains on only the 10 oldest days, so its results depend on that window choice. A longer window would favour it.
- **Synthetic world.** One generator, one family of fraud topologies, no drift between the train and test periods, and every fraud is charged back. The absolute numbers do not transfer to production; the relative comparisons hold only under these assumptions.
- **Search and effect size.** The hyperparameter grid has 4 points, and the proposed model's ranking gain over graph + naive (+0.011 PR-AUC) is small in absolute terms.
