# ring-sentinel — multi-seed validation results

Evaluation seeds: [43, 44, 45, 46, 47, 48, 49, 50, 51, 52] (n = 10). Development seed 42 was used while building the protocol and is **excluded** from every statistic below.
Cells show mean ± sample std [95% t-interval over seeds]. These are intervals across simulated worlds; the within-test-set sampling error is not added.

## Configuration

| item | value |
|---|---|
| dev_seed | 42 |
| eval_seeds | [43, 44, 45, 46, 47, 48, 49, 50, 51, 52] |
| events / days | 225,000 / 170 |
| windows (days) | warm-up [0,30); backtest train [30,85) labels@85; val [85,95) labels@140 (mature); final train [85,140) labels@140; test [140,170) true labels |
| LightGBM base params | {'learning_rate': 0.05, 'num_leaves': 31, 'min_child_samples': 50, 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1, 'seed': 42, 'deterministic': True, 'force_row_wise': True, 'num_threads': 2, 'verbose': -1, 'num_boost_round': 300} |
| selection | max validation PR-AUC over GRID per model; Platt + k on validation |
| k grid | 25 values, geomspace(0.05, 20) plus 1 |
| costs | false decline $5 + 0.1 x amount; approved fraud amount + $15 |
| scenarios | clean, rotate_25, rotate_50, rotate_100, split_100, split_200, split_300, split_500, rotate_50+split_200, rotate_100+split_300, unseen_stretch_x5, unseen_identity_churn, unseen_merchant_spread, unseen_all |
| software | python 3.12.5, numpy 2.1.1, pandas 2.3.2, lightgbm 4.7.0 |

Mean per seed: 77,515 final-train events (974 of 1,846 frauds observed at deploy), 13,440 validation events (311 fraud), 45,352 test events (729 fraud). Runtime per seed 563 s (5 parallel processes).

## A. Clean test set, all models

| model | PR-AUC | Recall @ 0.1% FPR | Recall @ 0.5% FPR | ECE | net $ regret |
|---|---|---|---|---|---|
| P: graph + delayed-feedback loss | 0.8876 ± 0.0289 [0.8669, 0.9083] | 0.8800 ± 0.0289 [0.8594, 0.9007] | 0.8809 ± 0.0295 [0.8598, 0.9020] | 0.0021 ± 0.0009 [0.0015, 0.0027] | $9,139 ± 1,662 [7,950, 10,327] |
| B2-naive: graph, naive labels | 0.8765 ± 0.0337 [0.8524, 0.9006] | 0.8578 ± 0.0382 [0.8304, 0.8852] | 0.8776 ± 0.0312 [0.8553, 0.8999] | 0.0051 ± 0.0028 [0.0031, 0.0071] | $17,951 ± 10,606 [10,364, 25,537] |
| B2-matured: graph, matured labels | 0.8832 ± 0.0331 [0.8595, 0.9069] | 0.8667 ± 0.0402 [0.8380, 0.8954] | 0.8783 ± 0.0315 [0.8558, 0.9008] | 0.0119 ± 0.0055 [0.0080, 0.0159] | $68,765 ± 67,202 [20,692, 116,839] |
| B1: tabular, naive labels | 0.7766 ± 0.0454 [0.7442, 0.8091] | 0.5573 ± 0.0676 [0.5090, 0.6057] | 0.7791 ± 0.0436 [0.7479, 0.8103] | 0.0101 ± 0.0057 [0.0060, 0.0142] | $47,348 ± 13,814 [37,466, 57,230] |
| Oracle: graph, true labels | 0.8885 ± 0.0280 [0.8685, 0.9085] | 0.8811 ± 0.0283 [0.8608, 0.9013] | 0.8817 ± 0.0288 [0.8611, 0.9023] | 0.0010 ± 0.0007 [0.0005, 0.0014] | $7,973 ± 1,509 [6,894, 9,052] |

### Paired comparison: proposed minus baseline (same seed)

Wins = seeds where P is better. The sign test is exact two-sided. The t-test is a one-sample t on the paired differences, Holm-adjusted over all 15 comparisons in this table.

| baseline | metric | Δ mean [95% CI] | wins / n | sign p | t p (Holm) | CI excludes 0? |
|---|---|---|---|---|---|---|
| B2-naive: graph, naive labels | PR-AUC | +0.0111 [+0.0049, +0.0173] | 10 / 10 | 0.002 | 0.027 | yes |
| B2-naive: graph, naive labels | Recall @ 0.1% FPR | +0.0222 [+0.0056, +0.0389] | 10 / 10 | 0.002 | 0.100 | yes |
| B2-naive: graph, naive labels | Recall @ 0.5% FPR | +0.0033 [-0.0015, +0.0081] | 6 / 10 | 0.125 | 0.283 | no |
| B2-naive: graph, naive labels | ECE | -0.0030 [-0.0049, -0.0011] | 10 / 10 | 0.002 | 0.049 | yes |
| B2-naive: graph, naive labels | Net $ regret | -8,812 [-15,555, -2,069] | 10 / 10 | 0.002 | 0.100 | yes |
| B2-matured: graph, matured labels | PR-AUC | +0.0044 [-0.0005, +0.0093] | 6 / 10 | 0.754 | 0.212 | no |
| B2-matured: graph, matured labels | Recall @ 0.1% FPR | +0.0134 [+0.0026, +0.0241] | 9 / 10 | 0.021 | 0.100 | yes |
| B2-matured: graph, matured labels | Recall @ 0.5% FPR | +0.0026 [-0.0011, +0.0062] | 6 / 10 | 0.289 | 0.283 | no |
| B2-matured: graph, matured labels | ECE | -0.0098 [-0.0137, -0.0059] | 10 / 10 | 0.002 | 0.003 | yes |
| B2-matured: graph, matured labels | Net $ regret | -59,627 [-106,798, -12,455] | 9 / 10 | 0.021 | 0.100 | yes |
| B1: tabular, naive labels | PR-AUC | +0.1110 [+0.0903, +0.1317] | 10 / 10 | 0.002 | 0.000 | yes |
| B1: tabular, naive labels | Recall @ 0.1% FPR | +0.3227 [+0.2781, +0.3674] | 10 / 10 | 0.002 | 0.000 | yes |
| B1: tabular, naive labels | Recall @ 0.5% FPR | +0.1018 [+0.0752, +0.1283] | 10 / 10 | 0.002 | 0.000 | yes |
| B1: tabular, naive labels | ECE | -0.0080 [-0.0121, -0.0039] | 10 / 10 | 0.002 | 0.016 | yes |
| B1: tabular, naive labels | Net $ regret | -38,210 [-47,652, -28,768] | 10 / 10 | 0.002 | 0.000 | yes |

## B. Model selection (validation only)

Grid (4 configs, fixed in advance): #0 {'num_leaves': 15, 'min_child_samples': 100}; #1 {'num_leaves': 31, 'min_child_samples': 50}; #2 {'num_leaves': 63, 'min_child_samples': 20}; #3 {'num_leaves': 31, 'min_child_samples': 50, 'feature_fraction': 0.5, 'lambda_l2': 10.0}

| model | config chosen (count per grid #) | k (mean, range) | val ECE raw → calibrated |
|---|---|---|---|
| P: graph + delayed-feedback loss | [0, 0, 0, 10] | 1.93 (0.37–3.48) | 0.0050 → 0.0014 |
| B2-naive: graph, naive labels | [0, 0, 0, 10] | 1.35 (0.29–2.71) | 0.0179 → 0.0023 |
| B2-matured: graph, matured labels | [2, 1, 4, 3] | 0.52 (0.14–2.11) | 0.0136 → 0.0025 |
| B1: tabular, naive labels | [0, 0, 0, 10] | 1.43 (0.61–2.71) | 0.0148 → 0.0023 |
| Oracle: graph, true labels | [4, 2, 2, 2] | 2.39 (0.61–5.74) | 0.0016 → 0.0008 |

Test-set ECE, raw → Platt-calibrated (calibrator fit on validation only):

| model | test ECE raw | test ECE calibrated |
|---|---|---|
| P: graph + delayed-feedback loss | 0.0014 ± 0.0005 [0.0010, 0.0017] | 0.0021 ± 0.0009 [0.0015, 0.0027] |
| B2-naive: graph, naive labels | 0.0089 ± 0.0018 [0.0076, 0.0102] | 0.0051 ± 0.0028 [0.0031, 0.0071] |
| B2-matured: graph, matured labels | 0.0029 ± 0.0015 [0.0019, 0.0040] | 0.0119 ± 0.0055 [0.0080, 0.0159] |
| B1: tabular, naive labels | 0.0068 ± 0.0022 [0.0052, 0.0083] | 0.0101 ± 0.0057 [0.0060, 0.0142] |
| Oracle: graph, true labels | 0.0013 ± 0.0007 [0.0008, 0.0018] | 0.0010 ± 0.0007 [0.0005, 0.0014] |

## C. Adversarial validation (fixed models; no tuning on any scenario)

PR-AUC (mean over seeds); Δ = mean paired change vs clean [95% CI].

| scenario | family | P: graph + delayed-feedback loss | B2-naive: graph, naive labels | B2-matured: graph, matured labels | B1: tabular, naive labels | Oracle: graph, true labels |
|---|---|---|---|---|---|---|
| clean | clean | 0.888 | 0.876 | 0.883 | 0.777 | 0.889 |
| rotate_25 | device rotation | 0.884 (Δ -0.004 [-0.007, -0.001]) | 0.861 (Δ -0.015 [-0.029, -0.002]) | 0.879 (Δ -0.004 [-0.007, -0.001]) | 0.777 (Δ +0.000 [+0.000, +0.000]) | 0.887 (Δ -0.001 [-0.002, -0.000]) |
| rotate_50 | device rotation | 0.879 (Δ -0.009 [-0.016, -0.003]) | 0.847 (Δ -0.030 [-0.053, -0.007]) | 0.874 (Δ -0.009 [-0.015, -0.002]) | 0.777 (Δ +0.000 [+0.000, +0.000]) | 0.886 (Δ -0.003 [-0.005, -0.001]) |
| rotate_100 | device rotation | 0.869 (Δ -0.019 [-0.031, -0.006]) | 0.823 (Δ -0.053 [-0.093, -0.014]) | 0.864 (Δ -0.020 [-0.036, -0.004]) | 0.777 (Δ +0.000 [+0.000, +0.000]) | 0.883 (Δ -0.006 [-0.009, -0.002]) |
| split_100 | amount splitting | 0.957 (Δ +0.070 [+0.052, +0.087]) | 0.925 (Δ +0.049 [+0.024, +0.073]) | 0.965 (Δ +0.081 [+0.069, +0.094]) | 0.322 (Δ -0.455 [-0.488, -0.422]) | 0.969 (Δ +0.080 [+0.065, +0.095]) |
| split_200 | amount splitting | 0.950 (Δ +0.062 [+0.051, +0.073]) | 0.940 (Δ +0.063 [+0.050, +0.076]) | 0.946 (Δ +0.063 [+0.052, +0.074]) | 0.791 (Δ +0.014 [-0.007, +0.035]) | 0.951 (Δ +0.062 [+0.052, +0.073]) |
| split_300 | amount splitting | 0.935 (Δ +0.047 [+0.039, +0.056]) | 0.926 (Δ +0.050 [+0.040, +0.060]) | 0.931 (Δ +0.048 [+0.040, +0.056]) | 0.835 (Δ +0.058 [+0.043, +0.074]) | 0.936 (Δ +0.047 [+0.039, +0.055]) |
| split_500 | amount splitting | 0.912 (Δ +0.025 [+0.019, +0.030]) | 0.903 (Δ +0.026 [+0.019, +0.033]) | 0.908 (Δ +0.024 [+0.019, +0.030]) | 0.827 (Δ +0.051 [+0.040, +0.061]) | 0.913 (Δ +0.025 [+0.019, +0.030]) |
| rotate_50+split_200 | combination | 0.945 (Δ +0.058 [+0.049, +0.067]) | 0.929 (Δ +0.053 [+0.042, +0.064]) | 0.941 (Δ +0.058 [+0.050, +0.066]) | 0.791 (Δ +0.014 [-0.007, +0.035]) | 0.949 (Δ +0.061 [+0.050, +0.071]) |
| rotate_100+split_300 | combination | 0.926 (Δ +0.038 [+0.031, +0.046]) | 0.901 (Δ +0.025 [+0.008, +0.042]) | 0.918 (Δ +0.035 [+0.024, +0.045]) | 0.835 (Δ +0.058 [+0.043, +0.074]) | 0.933 (Δ +0.045 [+0.037, +0.053]) |
| unseen_stretch_x5 | unseen | 0.838 (Δ -0.049 [-0.063, -0.036]) | 0.810 (Δ -0.067 [-0.088, -0.046]) | 0.832 (Δ -0.051 [-0.067, -0.036]) | 0.474 (Δ -0.303 [-0.369, -0.236]) | 0.843 (Δ -0.046 [-0.058, -0.034]) |
| unseen_identity_churn | unseen | 0.858 (Δ -0.030 [-0.045, -0.014]) | 0.825 (Δ -0.052 [-0.089, -0.014]) | 0.804 (Δ -0.079 [-0.159, +0.002]) | 0.213 (Δ -0.564 [-0.603, -0.524]) | 0.861 (Δ -0.027 [-0.044, -0.011]) |
| unseen_merchant_spread | unseen | 0.613 (Δ -0.274 [-0.335, -0.214]) | 0.541 (Δ -0.336 [-0.442, -0.229]) | 0.603 (Δ -0.280 [-0.357, -0.203]) | 0.777 (Δ +0.000 [+0.000, +0.000]) | 0.619 (Δ -0.270 [-0.326, -0.214]) |
| unseen_all | unseen | 0.335 (Δ -0.553 [-0.651, -0.455]) | 0.348 (Δ -0.528 [-0.620, -0.436]) | 0.270 (Δ -0.613 [-0.709, -0.517]) | 0.276 (Δ -0.501 [-0.537, -0.465]) | 0.404 (Δ -0.485 [-0.554, -0.415]) |

Net $ regret under each scenario (mean over seeds):

| scenario | P: graph + delayed-feedback loss | B2-naive: graph, naive labels | B2-matured: graph, matured labels | B1: tabular, naive labels | Oracle: graph, true labels |
|---|---|---|---|---|---|
| clean | $9,139 | $17,951 | $68,765 | $47,348 | $7,973 |
| rotate_25 | $10,032 | $19,001 | $68,935 | $47,348 | $9,764 |
| rotate_50 | $12,479 | $20,876 | $69,408 | $47,348 | $12,946 |
| rotate_100 | $15,571 | $22,408 | $70,506 | $47,348 | $17,616 |
| split_100 | $22,829 | $32,598 | $69,090 | $271,758 | $21,755 |
| split_200 | $9,286 | $18,792 | $68,861 | $60,269 | $8,749 |
| split_300 | $9,118 | $18,016 | $68,812 | $49,116 | $8,023 |
| split_500 | $9,080 | $17,819 | $68,751 | $46,550 | $7,975 |
| rotate_50+split_200 | $12,159 | $20,172 | $69,364 | $60,269 | $11,994 |
| rotate_100+split_300 | $13,839 | $20,545 | $70,147 | $49,116 | $12,509 |
| unseen_stretch_x5 | $10,698 | $17,962 | $68,816 | $69,873 | $9,425 |
| unseen_identity_churn | $15,219 | $20,444 | $70,509 | $234,534 | $17,765 |
| unseen_merchant_spread | $90,016 | $104,035 | $112,269 | $47,348 | $87,275 |
| unseen_all | $105,498 | $85,520 | $122,995 | $99,486 | $104,417 |

## D. Economic audit (clean test set)

| model | policy | false-decline $ (#) | approved-fraud $ (#) | net regret |
|---|---|---|---|---|
| P: graph + delayed-feedback loss | raw p, k = 1 | $827 (24) | $7,482 (88) | $8,308 ± 1,448 [7,272, 9,344] |
| P: graph + delayed-feedback loss | calibrated, k = 1 | $2,201 (85) | $7,098 (85) | $9,299 ± 1,821 [7,996, 10,601] |
| P: graph + delayed-feedback loss | calibrated, val k (deployed) | $1,982 (70) | $7,157 (85) | $9,139 ± 1,662 [7,950, 10,327] |
| B2-naive: graph, naive labels | raw p, k = 1 | $492 (13) | $36,405 (205) | $36,897 ± 23,981 [19,742, 54,052] |
| B2-naive: graph, naive labels | calibrated, k = 1 | $7,576 (331) | $7,329 (87) | $14,905 ± 3,195 [12,619, 17,190] |
| B2-naive: graph, naive labels | calibrated, val k (deployed) | $10,304 (474) | $7,647 (85) | $17,951 ± 10,606 [10,364, 25,537] |
| B2-matured: graph, matured labels | raw p, k = 1 | $522 (17) | $27,484 (119) | $28,006 ± 35,320 [2,740, 53,272] |
| B2-matured: graph, matured labels | calibrated, k = 1 | $9,904 (457) | $6,847 (85) | $16,752 ± 7,377 [11,475, 22,029] |
| B2-matured: graph, matured labels | calibrated, val k (deployed) | $62,744 (3181) | $6,021 (79) | $68,765 ± 67,202 [20,692, 116,839] |
| B1: tabular, naive labels | raw p, k = 1 | $7,085 (207) | $26,065 (205) | $33,150 ± 7,461 [27,813, 38,487] |
| B1: tabular, naive labels | calibrated, k = 1 | $40,671 (1193) | $10,861 (101) | $51,532 ± 12,187 [42,814, 60,250] |
| B1: tabular, naive labels | calibrated, val k (deployed) | $35,323 (1046) | $12,025 (106) | $47,348 ± 13,814 [37,466, 57,230] |
| Oracle: graph, true labels | raw p, k = 1 | $817 (29) | $7,027 (85) | $7,844 ± 1,171 [7,006, 8,682] |
| Oracle: graph, true labels | calibrated, k = 1 | $1,084 (39) | $6,987 (85) | $8,071 ± 1,313 [7,132, 9,010] |
| Oracle: graph, true labels | calibrated, val k (deployed) | $843 (31) | $7,130 (86) | $7,973 ± 1,509 [6,894, 9,052] |

Approve-everything loss: $234,944 per seed (mean).

Regret by amount bucket (deployed policy, mean $):

| model | $0-10 | $10-100 | $100-500 | $500+ |
|---|---|---|---|---|
| P: graph + delayed-feedback loss | 254 (FD 33 / AF 221) | 3,517 (FD 172 / AF 3,344) | 3,380 (FD 994 / AF 2,387) | 1,987 (FD 782 / AF 1,205) |
| B2-naive: graph, naive labels | 433 (FD 210 / AF 223) | 5,254 (FD 1,950 / AF 3,304) | 7,147 (FD 4,798 / AF 2,349) | 5,116 (FD 3,345 / AF 1,771) |
| B2-matured: graph, matured labels | 1,318 (FD 1,086 / AF 232) | 19,977 (FD 16,901 / AF 3,076) | 28,133 (FD 26,371 / AF 1,762) | 19,337 (FD 18,386 / AF 951) |
| B1: tabular, naive labels | 367 (FD 93 / AF 274) | 3,398 (FD 60 / AF 3,338) | 36,046 (FD 29,651 / AF 6,395) | 7,537 (FD 5,519 / AF 2,018) |
| Oracle: graph, true labels | 239 (FD 15 / AF 224) | 3,413 (FD 68 / AF 3,344) | 2,928 (FD 463 / AF 2,466) | 1,393 (FD 298 / AF 1,095) |

Prevalence sensitivity: regret / approve-all loss with fraud re-weighted ×w, decisions fixed (lower is better):

| model | x0.25 | x0.5 | x1 | x2 | x4 |
|---|---|---|---|---|---|
| P: graph + delayed-feedback loss | 0.067 | 0.050 | 0.042 | 0.037 | 0.035 |
| B2-naive: graph, naive labels | 0.217 | 0.127 | 0.082 | 0.060 | 0.049 |
| B2-matured: graph, matured labels | 1.118 | 0.573 | 0.301 | 0.164 | 0.096 |
| B1: tabular, naive labels | 0.699 | 0.376 | 0.215 | 0.134 | 0.094 |
| Oracle: graph, true labels | 0.046 | 0.040 | 0.036 | 0.035 | 0.034 |

### Why naive graph models lose money: in-sample predictions by label age at deploy

Mean raw P(fraud) predicted by each naive model on its own final-training rows, against the observed (censored) rate it was trained on and the true rate:

| bucket | true rate | observed rate | B1 tabular mean p | B2 graph mean p |
|---|---|---|---|---|
| age[0,14) | 0.0224 | 0.0000 | 0.0075 | 0.0032 |
| age[14,30) | 0.0238 | 0.0083 | 0.0111 | 0.0093 |
| age[30,45) | 0.0256 | 0.0228 | 0.0168 | 0.0203 |
| age[45,55) | 0.0231 | 0.0231 | 0.0161 | 0.0200 |
| test | 0.0161 | — | 0.0093 | 0.0072 |

Features most correlated with calendar time on final-training rows (mean r over seeds): device_comp_size +0.15, user_comp_size +0.15, user_device_pair_cnt +0.09, merchant_risk +0.07, device_risk_2hop +0.04, user_risk_2hop +0.04, user_merchant_pair_cnt +0.04, device_risk +0.04

## E. Serving

Seed 43, proposed model, single thread, run alone after the experiment:

| stage | p50 ms | p95 ms | p99 ms |
|---|---|---|---|
| feature_update_ms | 0.193 | 0.809 | 2.135 |
| inference_ms | 0.146 | 0.244 | 0.383 |
| total_ms | 0.348 | 1.018 | 2.382 |

Streaming vs batch max |dp| = 0.00e+00 over 5000 events.

## Figures

![fig_multiseed_ci.png](figures/fig_multiseed_ci.png)
![fig_paired_differences.png](figures/fig_paired_differences.png)
![fig_adversarial_curves.png](figures/fig_adversarial_curves.png)
![fig_adversarial_delta.png](figures/fig_adversarial_delta.png)
![fig_calibration.png](figures/fig_calibration.png)
![fig_regret_decomposition.png](figures/fig_regret_decomposition.png)
![fig_economic_sensitivity.png](figures/fig_economic_sensitivity.png)
