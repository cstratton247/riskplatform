# Independent Validation Report

*Generated 2026-12-04T14:39:27+00:00 UTC from the database and code at commit `4b05fcd9dc`; freeze `d420fbb17013` (commit `6c88fbe8e6`). Every number below is produced by code from stored results.*

## 1. Executive summary
- Primary label (quantile 0.80): best fold-averaged PR-AUC is `logit_full` (0.503); best log loss `random_forest` (0.436); best Brier `random_forest` (0.137).
- H1: ML beats HAR-logit (fold-mean PR-AUC): Supported: logit_tuned, random_forest (robustness run: Not supported)
- H2: ML beats VIX-only (fold-mean PR-AUC): Not supported (robustness run: Not supported)
- H4: ML beats GJR-GARCH (added after first results; own family): Supported: logit_tuned (robustness run: Not supported)
- H3: model overlay beats EWMA overlay on net Sharpe: Not supported (Sharpe diff +0.089, 95% CI -0.063 to +0.249, Holm p 0.762)
- Robustness, fixed 20% volatility label: H1 supported: logit_tuned, hist_gb, random_forest; H2 not supported; H4 supported: logit_tuned, hist_gb. The VIX-only model ranks significantly better than `hist_gb`, `random_forest` (Holm-adjusted).
- Overlay (net of costs): `model_random_forest` net Sharpe 0.857 vs best baseline `vix_target` 0.799; max drawdown -17.1% vs -33.7% for buy-and-hold.
- At 99% VaR, methods not rejected by the Kupiec test: `fhs_gjr_garch`.
- Data quality: 4 of 218 checks in the latest load did not pass; none blocked the load.
- Final holdout: evaluated once; results in Section 9.
- Final holdout (2024-01-02 to 2026-11-23, evaluated once): H1 supported: random_forest; H2 not supported; H4 not supported; H3 not supported (Sharpe diff +0.175, 95% CI -0.043 to +0.415, Holm p 0.450).
- Development verdicts repeated on the holdout for H1, H2, H3; not repeated for H4.
## 2. Scope, independence and approach

- Independence is simulated: the developer wrote the models and this report. A production validation would use a separate team.

The validation followed an outcomes-first approach: (1) review conceptual soundness and leakage controls, (2) review data and implementation,
(3) analyse out-of-sample outcomes and sensitivity, (4) disclose multiple testing, (5) record limitations, findings and a monitoring plan.
**Suggested model tier:** low materiality (research and demonstration); the validation depth reflects the project goal, not production risk appetite.
## 3. Conceptual soundness and leakage controls

A forecast is only meaningful if it uses information available at the time. Each risk below has a control and, where possible, an automated test.

| id | risk | control | enforced by |
|---|---|---|---|
| L1 | Label threshold uses future data | Threshold uses only RV_fwd(s) with s <= t-h; label_known_date stored | test_threshold_truncation_invariance, test_naive_threshold_would_fail_the_leakage_test |
| L2 | Overlapping labels straddle train/test | Training rows require label_known_date < test start (purge) | test_training_labels_are_known_before_the_test_block_and_overlap_is_purged |
| L3/L4 | Macro release timing and revisions | Vintage tables; reads only via point-in-time lookup | test_pit_monthly_matches_bruteforce_including_revisions, test_pit_daily_matches_bruteforce_and_respects_release_lag; verified on real data (UNRATE April 2020 visible only from 2020-05-08) |
| L5 | Look-ahead inside rolling features | Backward-only windows | test_truncation_invariance_of_every_feature, test_future_shocks_do_not_change_past_features, test_the_invariance_test_has_teeth |
| L6 | Scaling or fitting on all data | All preprocessing inside per-fold pipelines fit on training rows | test_test_period_labels_never_leak_into_predictions |
| L7 | Tuning on test folds / reusing the holdout | Inner purged CV only; holdout removed before experiments; freeze manifest; single-use holdout | test_inner_splits_are_purged_and_chronological, test_final_holdout_cannot_influence_anything, freeze tests |
| L8 | Multiple testing | Pre-declared hypotheses, trial log, Holm adjustment within families | see Section 6 |
| L9 | Adjusted-price artifacts | Features use returns and ratios, never price levels | design review |
| L10 | Vendor restatement | Raw pulls retained with hashes; revision check; data fingerprint at freeze | see issue D-08 |
| L11 | Calendar misalignment | NYSE calendar; macro forward-fill only from past values; stale-calendar guard | test_rows_beyond_a_stale_calendar_block_instead_of_being_dropped |
| L12 | Survivorship bias | Not applicable at Tier 1 (one index, fixed ETFs); a Tier 2 constraint | n/a |
| L13 | Optimistic backtest execution | Two-day execution lag, costs, no leverage | test_exposure_decided_at_close_applies_two_days_later, test_turnover_costs_and_cash |
## 4. Data and implementation review

### Data-quality results

Most recent full load: 218 checks across 27 series; 4 did not pass.

| check_name | total | failed |
|---|---|---|
| return_outliers | 20 | 2 |
| non_trading_rows_dropped | 1 | 1 |
| stale_prices | 21 | 1 |
| duplicate_dates | 21 | 0 |
| close_outside_range | 21 | 0 |
| missing_trading_days | 21 | 0 |
| high_below_low | 21 | 0 |
| first_vintage_lag | 2 | 0 |
| non_positive_price | 21 | 0 |
| null_close | 21 | 0 |
| non_trading_dates | 21 | 0 |
| staleness | 6 | 0 |
| vendor_revision_close | 21 | 0 |


Checks that did not pass (warnings are retained for review; errors block a load):

| pipeline | check_name | entity | severity | details |
|---|---|---|---|---|
| load_prices | non_trading_rows_dropped | ^VIX | warn | {"rows": [{"date": "2026-05-25", "close": 16.59000015258789}, {"date": "2026-09-07", "close": 15.3000001907348 |
| load_prices | stale_prices | SHY | warn | {"max_identical_closes": 5} |
| load_prices | return_outliers | XLF | warn | {"count": 3, "sample": ["2008-12-01", "2009-01-20", "2009-03-23"], "threshold": 0.15} |
| load_prices | return_outliers | XLE | warn | {"count": 5, "sample": ["2008-10-09", "2008-10-13", "2008-10-15", "2020-03-09", "2020-03-18"], "threshold": 0. |

### Issues found and resolved during development

| id | area | issue | how found | resolution |
|---|---|---|---|---|
| D-01 | Feature load | Warm-up gaps were stored as NaN (1,789 rows) because pandas 3 `stack()` no longer drops them. | Row count equalled features x days exactly | Explicit finite filter, unit test, and a database CHECK constraint (migration 003) |
| D-02 | Price load | `^VIX` carried two rows dated on exchange holidays (values differed from the prior close). | Data-quality check `non_trading_dates` | Drop-and-flag rule for a tiny off-calendar share; raw pull keeps the rows |
| D-03 | Price refresh | A stale trading calendar made new, real trading days look like off-calendar filler and be dropped for every ticker. | Warning on every ticker; row counts unchanged after a refresh | Calendar extends on every load; rows beyond the calendar now block (`calendar_stale`) |
| D-04 | Evaluation | Pooled metrics mixed within-year ranking with year-to-year base-rate shifts (a no-skill model scored far from 0.5 pooled). | First benchmark results | Primary metric changed to fold-averaged PR-AUC; recorded as a post-hoc decision |
| D-05 | Evaluation | GARCH rung (listed in the spec) was implemented after the first results were seen. | Process review | Reported as its own comparison family |
| D-06 | Testing | Several of the developer's own test expectations were wrong while the code was right (Kupiec zero-exception case, Christoffersen threshold, single-day de-risk turnover, EWMA initialization). | Failing tests checked against hand calculations | Tests corrected; no production code changed |
| D-07 | Model | Own GJR-GARCH implementation (scipy) instead of a library. | Independent check | Parameter-recovery tests and a cross-check against the `arch` library |
| D-08 | Data vendor | Across repeated data pulls, fold-mean PR-AUC moved in the third or fourth decimal for most models, and by roughly 0.004 for one tree-based model under the sparser 90th-percentile label. `riskplatform revisions` confirmed that the vendor restates adjusted closes between pulls (16 of 21 tickers; largest relative change 2.5e-6; raw close never; measured on two pulls 2 h 45 min apart). That this restatement is the whole cause was not isolated by experiment; tree models amplify small input changes. | Repeated refresh, then a diff of the two latest stored pulls | Disclosed as a noise floor that is larger for tree models on sparse labels. The revision check now covers adjusted close (tolerance 1e-4), `riskplatform revisions` diffs pulls, the data is fingerprinted at freeze, and no reload is allowed between freeze and holdout |
## 5. Outcomes analysis
### Fold-averaged metrics, primary label (quantile 0.80)

| model | pr_auc | roc_auc | brier | log_loss | ece | folds_beat_har |
|---|---|---|---|---|---|---|
| logit_full | 0.503 | 0.763 | 0.147 | 0.491 | 0.159 | 9 |
| logit_tuned | 0.500 | 0.741 | 0.149 | 0.492 | 0.164 | 9 |
| vix_logit | 0.469 | 0.716 | 0.148 | 0.465 | 0.146 | 7 |
| random_forest | 0.446 | 0.751 | 0.137 | 0.436 | 0.121 | 8 |
| garch_logit | 0.419 | 0.687 | 0.138 | 0.441 | 0.121 | 7 |
| hist_gb | 0.415 | 0.740 | 0.146 | 0.478 | 0.145 | 7 |
| har_logit | 0.383 | 0.695 | 0.140 | 0.457 | 0.123 | 0 |
| persistence_logit | 0.373 | 0.683 | 0.145 | 0.462 | 0.129 | 4 |
| prevalence | 0.208 | 0.500 | 0.167 | 0.517 | 0.130 | 1 |
PR-AUC by test year:

| scope | garch_logit | har_logit | hist_gb | logit_full | logit_tuned | persistence_logit | prevalence | random_forest | vix_logit |
|---|---|---|---|---|---|---|---|---|---|
| wf_2013 | 0.145 | 0.128 | 0.154 | 0.262 | 0.262 | 0.155 | 0.103 | 0.210 | 0.295 |
| wf_2014 | 0.476 | 0.370 | 0.294 | 0.572 | 0.559 | 0.397 | 0.234 | 0.567 | 0.605 |
| wf_2015 | 0.536 | 0.480 | 0.469 | 0.588 | 0.583 | 0.474 | 0.278 | 0.538 | 0.619 |
| wf_2016 | 0.556 | 0.407 | 0.422 | 0.574 | 0.637 | 0.381 | 0.131 | 0.486 | 0.692 |
| wf_2017 | 0.097 | 0.083 | 0.165 | 0.137 | 0.095 | 0.107 | 0.104 | 0.136 | 0.137 |
| wf_2018 | 0.807 | 0.821 | 0.721 | 0.789 | 0.791 | 0.765 | 0.474 | 0.759 | 0.821 |
| wf_2019 | 0.319 | 0.338 | 0.394 | 0.373 | 0.377 | 0.334 | 0.103 | 0.353 | 0.305 |
| wf_2020 | 0.705 | 0.706 | 0.781 | 0.688 | 0.649 | 0.698 | 0.285 | 0.693 | 0.678 |
| wf_2021 | 0.252 | 0.208 | 0.367 | 0.613 | 0.613 | 0.227 | 0.115 | 0.376 | 0.232 |
| wf_2022 | 0.641 | 0.568 | 0.728 | 0.739 | 0.739 | 0.532 | 0.450 | 0.708 | 0.737 |
| wf_2023 | 0.070 | 0.100 | 0.067 | 0.196 | 0.196 | 0.038 | 0.016 | 0.083 | 0.039 |

Share of elevated days per test year (no-skill model's prevalence):

| scope | prevalence |
|---|---|
| wf_2013 | 0.103 |
| wf_2014 | 0.234 |
| wf_2015 | 0.278 |
| wf_2016 | 0.131 |
| wf_2017 | 0.104 |
| wf_2018 | 0.474 |
| wf_2019 | 0.103 |
| wf_2020 | 0.285 |
| wf_2021 | 0.115 |
| wf_2022 | 0.450 |
| wf_2023 | 0.016 |
### Pre-declared comparisons (ML vs HAR / VIX)

- `logit_tuned` vs `har_logit`: PR-AUC difference +0.118 (95% CI +0.060 to +0.168; Holm p = 0.006) - supported (CI excludes zero in favor of the model; significant after Holm). Log-loss difference +0.0346 (favors the benchmark; DM Holm p = 0.121, not significant).
- `logit_tuned` vs `vix_logit`: PR-AUC difference +0.031 (95% CI -0.028 to +0.073; Holm p = 0.548) - not distinguishable from zero. Log-loss difference +0.0267 (favors the benchmark; DM Holm p = 0.300, not significant).
- `hist_gb` vs `har_logit`: PR-AUC difference +0.032 (95% CI -0.010 to +0.095; Holm p = 0.366) - not distinguishable from zero. Log-loss difference +0.0211 (favors the benchmark; DM Holm p = 0.415, not significant).
- `hist_gb` vs `vix_logit`: PR-AUC difference -0.054 (95% CI -0.113 to -0.002; Holm p = 0.176) - favors the benchmark (CI excludes zero). Log-loss difference +0.0132 (favors the benchmark; DM Holm p = 0.420, not significant).
- `random_forest` vs `har_logit`: PR-AUC difference +0.064 (95% CI +0.020 to +0.119; Holm p = 0.020) - supported (CI excludes zero in favor of the model; significant after Holm). Log-loss difference -0.0213 (favors the model; DM Holm p = 0.179, not significant).
- `random_forest` vs `vix_logit`: PR-AUC difference -0.023 (95% CI -0.070 to +0.018; Holm p = 0.548) - not distinguishable from zero. Log-loss difference -0.0292 (favors the model; DM Holm p = 0.005, significant).
### ML vs GARCH (own family; added after first results)

- `logit_tuned` vs `garch_logit`: PR-AUC difference +0.081 (95% CI +0.023 to +0.126; Holm p = 0.006) - supported (CI excludes zero in favor of the model; significant after Holm). Log-loss difference +0.0504 (favors the benchmark; DM Holm p = 0.002, significant).
- `hist_gb` vs `garch_logit`: PR-AUC difference -0.004 (95% CI -0.051 to +0.057; Holm p = 1.000) - not distinguishable from zero. Log-loss difference +0.0369 (favors the benchmark; DM Holm p = 0.031, significant).
- `random_forest` vs `garch_logit`: PR-AUC difference +0.028 (95% CI -0.010 to +0.070; Holm p = 0.312) - not distinguishable from zero. Log-loss difference -0.0055 (favors the model; DM Holm p = 0.444, not significant).
### Robustness: label quantile 0.90

| model | pr_auc | roc_auc | brier | log_loss | ece | folds_beat_har |
|---|---|---|---|---|---|---|
| vix_logit | 0.405 | 0.740 | 0.096 | 0.332 | 0.103 | 9 |
| logit_tuned | 0.391 | 0.771 | 0.095 | 0.344 | 0.099 | 8 |
| random_forest | 0.389 | 0.743 | 0.090 | 0.314 | 0.086 | 7 |
| logit_full | 0.374 | 0.796 | 0.099 | 0.384 | 0.105 | 8 |
| garch_logit | 0.347 | 0.675 | 0.091 | 0.316 | 0.089 | 8 |
| hist_gb | 0.329 | 0.731 | 0.098 | 0.342 | 0.096 | 8 |
| persistence_logit | 0.318 | 0.664 | 0.095 | 0.332 | 0.100 | 6 |
| har_logit | 0.306 | 0.663 | 0.091 | 0.328 | 0.092 | 0 |
| prevalence | 0.132 | 0.500 | 0.107 | 0.372 | 0.088 | 1 |

- `logit_tuned` vs `har_logit`: PR-AUC difference +0.085 (95% CI -0.017 to +0.142; Holm p = 0.408) - not distinguishable from zero. Log-loss difference +0.0162 (favors the benchmark; DM Holm p = 1.000, not significant).
- `logit_tuned` vs `vix_logit`: PR-AUC difference -0.015 (95% CI -0.097 to +0.032; Holm p = 0.912) - not distinguishable from zero. Log-loss difference +0.0120 (favors the benchmark; DM Holm p = 1.000, not significant).
- `hist_gb` vs `har_logit`: PR-AUC difference +0.023 (95% CI -0.046 to +0.084; Holm p = 0.912) - not distinguishable from zero. Log-loss difference +0.0142 (favors the benchmark; DM Holm p = 1.000, not significant).
- `hist_gb` vs `vix_logit`: PR-AUC difference -0.076 (95% CI -0.152 to -0.018; Holm p = 0.072) - favors the benchmark (CI excludes zero). Log-loss difference +0.0100 (favors the benchmark; DM Holm p = 1.000, not significant).
- `random_forest` vs `har_logit`: PR-AUC difference +0.084 (95% CI +0.011 to +0.134; Holm p = 0.160) - CI excludes zero in favor of the model, but not significant after Holm correction. Log-loss difference -0.0132 (favors the model; DM Holm p = 1.000, not significant).
- `random_forest` vs `vix_logit`: PR-AUC difference -0.016 (95% CI -0.080 to +0.026; Holm p = 0.912) - not distinguishable from zero. Log-loss difference -0.0174 (favors the model; DM Holm p = 0.112, not significant).
### Robustness: fixed volatility threshold (20% annualized)

Elevated means the next 5 days' realized volatility exceeds a fixed level, declared before any results. Unlike the primary label this does not adapt to the volatility regime, so the share of elevated days swings by year; years with no elevated days (wf_2017) have undefined PR-AUC and drop out of the fold averages.

| model | pr_auc | roc_auc | brier | log_loss | ece | folds_beat_har |
|---|---|---|---|---|---|---|
| vix_logit | 0.503 | 0.802 | 0.090 | 0.299 | 0.075 | 10 |
| logit_full | 0.486 | 0.793 | 0.093 | 0.319 | 0.075 | 9 |
| logit_tuned | 0.482 | 0.784 | 0.090 | 0.311 | 0.064 | 9 |
| hist_gb | 0.468 | 0.772 | 0.089 | 0.301 | 0.062 | 9 |
| random_forest | 0.452 | 0.778 | 0.092 | 0.310 | 0.068 | 9 |
| garch_logit | 0.427 | 0.748 | 0.097 | 0.326 | 0.077 | 9 |
| persistence_logit | 0.372 | 0.723 | 0.108 | 0.357 | 0.095 | 9 |
| har_logit | 0.339 | 0.703 | 0.103 | 0.344 | 0.076 | 0 |
| prevalence | 0.186 | 0.500 | 0.152 | 0.487 | 0.181 | 0 |

Share of elevated days per test year:

| scope | prevalence |
|---|---|
| wf_2013 | 0.036 |
| wf_2014 | 0.063 |
| wf_2015 | 0.139 |
| wf_2016 | 0.135 |
| wf_2017 | 0.000 |
| wf_2018 | 0.251 |
| wf_2019 | 0.079 |
| wf_2020 | 0.411 |
| wf_2021 | 0.115 |
| wf_2022 | 0.586 |
| wf_2023 | 0.048 |

- `logit_tuned` vs `har_logit`: PR-AUC difference +0.144 (95% CI +0.091 to +0.217; Holm p = 0.006) - supported (CI excludes zero in favor of the model; significant after Holm). Log-loss difference -0.0327 (favors the model; DM Holm p = 0.076, not significant).
- `logit_tuned` vs `vix_logit`: PR-AUC difference -0.021 (95% CI -0.047 to +0.011; Holm p = 0.144) - not distinguishable from zero. Log-loss difference +0.0124 (favors the benchmark; DM Holm p = 0.637, not significant).
- `hist_gb` vs `har_logit`: PR-AUC difference +0.129 (95% CI +0.076 to +0.198; Holm p = 0.006) - supported (CI excludes zero in favor of the model; significant after Holm). Log-loss difference -0.0427 (favors the model; DM Holm p = 0.000, significant).
- `hist_gb` vs `vix_logit`: PR-AUC difference -0.035 (95% CI -0.061 to -0.010; Holm p = 0.020) - favors the benchmark (CI excludes zero). Log-loss difference +0.0023 (favors the benchmark; DM Holm p = 0.718, not significant).
- `random_forest` vs `har_logit`: PR-AUC difference +0.114 (95% CI +0.065 to +0.168; Holm p = 0.006) - supported (CI excludes zero in favor of the model; significant after Holm). Log-loss difference -0.0340 (favors the model; DM Holm p = 0.000, significant).
- `random_forest` vs `vix_logit`: PR-AUC difference -0.051 (95% CI -0.095 to -0.021; Holm p = 0.006) - favors the benchmark (CI excludes zero). Log-loss difference +0.0110 (favors the benchmark; DM Holm p = 0.285, not significant).
### Hypothesis scorecard

| hypothesis | q=0.80 (primary) | q=0.90 (robustness) |
|---|---|---|
| H1: ML beats HAR-logit (fold-mean PR-AUC) | Supported: logit_tuned, random_forest | Not supported |
| H2: ML beats VIX-only (fold-mean PR-AUC) | Not supported | Not supported |
| H4: ML beats GJR-GARCH (added after first results; own family) | Supported: logit_tuned | Not supported |
| H3: model overlay beats EWMA overlay on net Sharpe | Not supported (Sharpe diff +0.089, 95% CI -0.063 to +0.249, Holm p 0.762) | not run |
### Drivers, calibration and regime stability (RQ3)

All figures are out of sample over the walk-forward folds. Regimes by VIX on the forecast date: calm below 15, stressed at or above 25, normal between; they only group days and are never a model input.

**What the models rely on** (rise in log loss when a feature group is shuffled; magnitudes are comparable within a model, not across models):

- `hist_gb`: largest per-feature reliance on group `returns` (log-loss rise 0.0128 per feature; positive in 10 of 11 years); top single feature `ret_21d` (0.0355, positive in 9 of 11).
- `logit_full`: largest per-feature reliance on group `implied_vol` (log-loss rise 0.0419 per feature; positive in 10 of 11 years); top single feature `vix_level` (0.1558, positive in 10 of 11).
- `logit_tuned`: largest per-feature reliance on group `backward_vol` (log-loss rise 0.0156 per feature; positive in 10 of 11 years); top single feature `vix_level` (0.0490, positive in 10 of 11).
- `random_forest`: largest per-feature reliance on group `returns` (log-loss rise 0.0093 per feature; positive in 11 of 11 years); top single feature `ret_21d` (0.0203, positive in 9 of 11).

Group importance:

| model | group | n_features | mean_delta | delta_per_feature | folds_positive | n_folds |
|---|---|---|---|---|---|---|
| hist_gb | returns | 4 | 0.0511 | 0.0128 | 10 | 11 |
| hist_gb | implied_vol | 4 | 0.0146 | 0.0037 | 10 | 11 |
| hist_gb | macro | 2 | 0.0087 | 0.0044 | 6 | 11 |
| hist_gb | rates | 5 | 0.0026 | 0.0005 | 7 | 11 |
| hist_gb | volume | 1 | 0.0023 | 0.0023 | 7 | 11 |
| hist_gb | range_vol | 2 | 0.0014 | 0.0007 | 7 | 11 |
| hist_gb | downside | 2 | 0.0002 | 0.0001 | 5 | 11 |
| hist_gb | backward_vol | 3 | -0.0002 | -0.0001 | 4 | 11 |
| hist_gb | cross_section | 2 | -0.0002 | -0.0001 | 4 | 11 |
| logit_full | implied_vol | 4 | 0.1675 | 0.0419 | 10 | 11 |
| logit_full | backward_vol | 3 | 0.0793 | 0.0264 | 10 | 11 |
| logit_full | returns | 4 | 0.0700 | 0.0175 | 10 | 11 |
| logit_full | downside | 2 | 0.0384 | 0.0192 | 8 | 11 |
| logit_full | range_vol | 2 | 0.0208 | 0.0104 | 9 | 11 |
| logit_full | macro | 2 | 0.0031 | 0.0015 | 5 | 11 |
| logit_full | volume | 1 | 0.0010 | 0.0010 | 6 | 11 |
| logit_full | rates | 5 | -0.0006 | -0.0001 | 7 | 11 |
| logit_full | cross_section | 2 | -0.0008 | -0.0004 | 5 | 11 |
| logit_tuned | returns | 4 | 0.0560 | 0.0140 | 9 | 11 |
| logit_tuned | backward_vol | 3 | 0.0468 | 0.0156 | 10 | 11 |
| logit_tuned | implied_vol | 4 | 0.0428 | 0.0107 | 11 | 11 |
| logit_tuned | downside | 2 | 0.0261 | 0.0130 | 5 | 11 |
| logit_tuned | range_vol | 2 | 0.0216 | 0.0108 | 10 | 11 |
| logit_tuned | volume | 1 | 0.0026 | 0.0026 | 7 | 11 |
| logit_tuned | cross_section | 2 | 0.0004 | 0.0002 | 6 | 11 |
| logit_tuned | macro | 2 | -0.0011 | -0.0006 | 4 | 11 |
| logit_tuned | rates | 5 | -0.0017 | -0.0003 | 8 | 11 |
| random_forest | returns | 4 | 0.0372 | 0.0093 | 11 | 11 |
| random_forest | implied_vol | 4 | 0.0117 | 0.0029 | 10 | 11 |
| random_forest | downside | 2 | 0.0026 | 0.0013 | 8 | 11 |
| random_forest | backward_vol | 3 | 0.0023 | 0.0008 | 10 | 11 |
| random_forest | range_vol | 2 | 0.0018 | 0.0009 | 7 | 11 |
| random_forest | volume | 1 | 0.0011 | 0.0011 | 8 | 11 |
| random_forest | rates | 5 | 0.0011 | 0.0002 | 8 | 11 |
| random_forest | macro | 2 | 0.0010 | 0.0005 | 6 | 11 |
| random_forest | cross_section | 2 | 0.0000 | 0.0000 | 5 | 11 |

**Calibration** (slope 1 and intercept 0 are perfect):

- `har_logit` is consistent with calibrated (slope 0.89, 95% interval 0.60 to 1.18; the interval contains 1).
- `hist_gb` is overconfident (slope 0.58, 95% interval 0.40 to 0.73; entirely below 1).
- `logit_full` is overconfident (slope 0.50, 95% interval 0.35 to 0.66; entirely below 1).
- `logit_tuned` is overconfident (slope 0.51, 95% interval 0.35 to 0.68; entirely below 1).
- `random_forest` is consistent with calibrated (slope 0.99, 95% interval 0.74 to 1.27; the interval contains 1).
- `vix_logit` is consistent with calibrated (slope 1.24, 95% interval 0.87 to 1.79; the interval contains 1).

| model | slope | slope_lo | slope_hi | intercept | intercept_lo | intercept_hi |
|---|---|---|---|---|---|---|
| har_logit | 0.889 | 0.598 | 1.184 | -0.060 | -0.584 | 0.359 |
| hist_gb | 0.577 | 0.401 | 0.730 | -0.527 | -0.983 | -0.153 |
| logit_full | 0.501 | 0.348 | 0.655 | -0.713 | -1.104 | -0.360 |
| logit_tuned | 0.506 | 0.346 | 0.678 | -0.676 | -1.089 | -0.341 |
| random_forest | 0.986 | 0.737 | 1.273 | -0.067 | -0.541 | 0.337 |
| vix_logit | 1.238 | 0.868 | 1.787 | 0.423 | -0.295 | 1.253 |

**Performance by volatility regime** (ROC-AUC with 95% block-bootstrap interval; PR-AUC is omitted because base rates differ by regime):

- calm days (n = 1,244, base rate 8.8%): ROC-AUC interval excludes 0.5 from above for no model; from below for `vix_logit`.
- normal days (n = 1,169, base rate 24.7%): ROC-AUC interval excludes 0.5 from above for `har_logit`, `hist_gb`, `logit_full`, `logit_tuned`, `random_forest`.
- stressed days (n = 355, base rate 50.4%): ROC-AUC interval excludes 0.5 from above for `har_logit`, `hist_gb`, `logit_full`, `logit_tuned`, `random_forest`.
- 18 regime intervals were examined; at 95% about 0.9 would exclude 0.5 by chance alone.

| model | regime | n | prevalence | mean_forecast | roc_auc | roc_auc_lo | roc_auc_hi | log_loss |
|---|---|---|---|---|---|---|---|---|
| har_logit | calm | 1,244 | 0.088 | 0.118 | 0.480 | 0.390 | 0.572 | 0.335 |
| har_logit | normal | 1,169 | 0.247 | 0.226 | 0.684 | 0.602 | 0.747 | 0.531 |
| har_logit | stressed | 355 | 0.504 | 0.384 | 0.744 | 0.612 | 0.838 | 0.644 |
| hist_gb | calm | 1,244 | 0.088 | 0.110 | 0.545 | 0.462 | 0.621 | 0.318 |
| hist_gb | normal | 1,169 | 0.247 | 0.253 | 0.637 | 0.540 | 0.718 | 0.585 |
| hist_gb | stressed | 355 | 0.504 | 0.488 | 0.742 | 0.611 | 0.834 | 0.686 |
| logit_full | calm | 1,244 | 0.088 | 0.074 | 0.464 | 0.368 | 0.561 | 0.358 |
| logit_full | normal | 1,169 | 0.247 | 0.307 | 0.639 | 0.542 | 0.730 | 0.590 |
| logit_full | stressed | 355 | 0.504 | 0.663 | 0.817 | 0.709 | 0.877 | 0.632 |
| logit_tuned | calm | 1,244 | 0.088 | 0.077 | 0.443 | 0.357 | 0.538 | 0.347 |
| logit_tuned | normal | 1,169 | 0.247 | 0.286 | 0.616 | 0.516 | 0.693 | 0.584 |
| logit_tuned | stressed | 355 | 0.504 | 0.635 | 0.761 | 0.621 | 0.844 | 0.693 |
| random_forest | calm | 1,244 | 0.088 | 0.116 | 0.537 | 0.468 | 0.619 | 0.308 |
| random_forest | normal | 1,169 | 0.247 | 0.244 | 0.676 | 0.597 | 0.760 | 0.526 |
| random_forest | stressed | 355 | 0.504 | 0.474 | 0.773 | 0.651 | 0.848 | 0.585 |
| vix_logit | calm | 1,244 | 0.088 | 0.114 | 0.401 | 0.322 | 0.495 | 0.309 |
| vix_logit | normal | 1,169 | 0.247 | 0.213 | 0.539 | 0.458 | 0.623 | 0.564 |
| vix_logit | stressed | 355 | 0.504 | 0.403 | 0.585 | 0.413 | 0.714 | 0.688 |

**Caveats**

- Importance is out-of-sample permutation importance: the rise in test-fold log loss when a column is shuffled in a fitted model. It describes what the model relies on, not what causes volatility.
- Correlated features share credit when permuted singly, so single-feature deltas understate each feature; the group-level view permutes related features together and is the better guide.
- Groups differ in size, and shuffling more columns together raises a group's delta mechanically; delta_per_feature divides by group size as a crude correction. Neither number is a causal effect.
- Regime ROC-AUC intervals are 95% block-bootstrap intervals over the whole dated series; with few positive days in the calm regime they are wide, and an interval containing 0.5 means no demonstrated skill.
- Regimes are defined by the VIX level on the forecast date (calm / normal / stressed) and are used only to group days for reporting. Regime PR-AUC is not comparable across regimes because base rates differ.
- Folds overlap in no test day, but daily rows within a fold are dependent (5-day overlapping labels); calibration intervals therefore use a stationary block bootstrap.
### Decision-level overlay (2013-01-04 to 2023-12-29; 5 bps, 2-day lag)

| index | ann_return | ann_vol | sharpe | max_drawdown | calmar | cvar95_daily | avg_exposure | turnover_per_year |
|---|---|---|---|---|---|---|---|---|
| buy_hold | 0.134 | 0.170 | 0.757 | -0.337 | 0.398 | -0.026 | 1.000 | 0.091 |
| static_matched | 0.109 | 0.134 | 0.757 | -0.272 | 0.402 | -0.020 | 0.784 | 0.071 |
| ewma_vol_target | 0.087 | 0.100 | 0.768 | -0.132 | 0.661 | -0.016 | 0.762 | 3.948 |
| vix_target | 0.074 | 0.079 | 0.799 | -0.124 | 0.596 | -0.012 | 0.626 | 8.035 |
| model_random_forest | 0.101 | 0.105 | 0.857 | -0.171 | 0.590 | -0.016 | 0.784 | 8.977 |
| model_logit_tuned | 0.094 | 0.099 | 0.832 | -0.175 | 0.534 | -0.016 | 0.763 | 10.132 |

Episodes (total return and max drawdown within the window):

| strategy /  | total_return / covid_crash | total_return / year_2022 | max_drawdown / covid_crash | max_drawdown / year_2022 |
|---|---|---|---|---|
| buy_hold | -0.132 | -0.182 | -0.337 | -0.245 |
| ewma_vol_target | -0.094 | -0.096 | -0.132 | -0.131 |
| model_logit_tuned | -0.035 | -0.163 | -0.080 | -0.175 |
| model_random_forest | -0.043 | -0.144 | -0.124 | -0.171 |
| static_matched | -0.098 | -0.138 | -0.272 | -0.193 |
| vix_target | -0.051 | -0.099 | -0.102 | -0.124 |

Sharpe differences (95% block bootstrap, Holm within family):

| model_rule | vs | sharpe_diff | ci_low | ci_high | p_boot | p_holm |
|---|---|---|---|---|---|---|
| model_random_forest | buy_hold | 0.100 | -0.147 | 0.334 | 0.580 | 0.852 |
| model_random_forest | ewma_vol_target | 0.089 | -0.063 | 0.249 | 0.254 | 0.762 |
| model_random_forest | vix_target | 0.058 | -0.080 | 0.181 | 0.426 | 0.852 |
| model_logit_tuned | buy_hold | 0.075 | -0.265 | 0.411 | 0.796 | 1.000 |
| model_logit_tuned | ewma_vol_target | 0.064 | -0.126 | 0.268 | 0.526 | 1.000 |
| model_logit_tuned | vix_target | 0.033 | -0.132 | 0.211 | 0.744 | 1.000 |

Net Sharpe across lag, cost and target-volatility settings:

| lag | cost_bps | target_vol | buy_hold | static_matched | ewma_vol_target | vix_target | model_random_forest | model_logit_tuned |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.080 | 0.756 | 0.756 | 0.811 | 0.854 | 0.923 | 0.960 |
| 1 | 0 | 0.100 | 0.756 | 0.756 | 0.822 | 0.851 | 0.923 | 0.960 |
| 1 | 0 | 0.120 | 0.756 | 0.756 | 0.866 | 0.839 | 0.923 | 0.960 |
| 1 | 2 | 0.080 | 0.756 | 0.756 | 0.801 | 0.833 | 0.906 | 0.940 |
| 1 | 2 | 0.100 | 0.756 | 0.756 | 0.814 | 0.831 | 0.906 | 0.940 |
| 1 | 2 | 0.120 | 0.756 | 0.756 | 0.860 | 0.820 | 0.906 | 0.940 |
| 1 | 5 | 0.080 | 0.756 | 0.756 | 0.785 | 0.802 | 0.880 | 0.909 |
| 1 | 5 | 0.100 | 0.756 | 0.756 | 0.802 | 0.800 | 0.880 | 0.909 |
| 1 | 5 | 0.120 | 0.756 | 0.756 | 0.852 | 0.792 | 0.880 | 0.909 |
| 1 | 10 | 0.080 | 0.755 | 0.755 | 0.759 | 0.749 | 0.837 | 0.857 |
| 1 | 10 | 0.100 | 0.755 | 0.755 | 0.782 | 0.748 | 0.837 | 0.857 |
| 1 | 10 | 0.120 | 0.755 | 0.755 | 0.838 | 0.745 | 0.837 | 0.857 |
| 2 | 0 | 0.080 | 0.757 | 0.757 | 0.770 | 0.852 | 0.900 | 0.883 |
| 2 | 0 | 0.100 | 0.757 | 0.757 | 0.788 | 0.850 | 0.900 | 0.883 |
| 2 | 0 | 0.120 | 0.757 | 0.757 | 0.839 | 0.835 | 0.900 | 0.883 |
| 2 | 2 | 0.080 | 0.757 | 0.757 | 0.760 | 0.831 | 0.883 | 0.863 |
| 2 | 2 | 0.100 | 0.757 | 0.757 | 0.780 | 0.829 | 0.883 | 0.863 |
| 2 | 2 | 0.120 | 0.757 | 0.757 | 0.834 | 0.816 | 0.883 | 0.863 |
| 2 | 5 | 0.080 | 0.757 | 0.757 | 0.744 | 0.800 | 0.857 | 0.832 |
| 2 | 5 | 0.100 | 0.757 | 0.757 | 0.768 | 0.799 | 0.857 | 0.832 |
| 2 | 5 | 0.120 | 0.757 | 0.757 | 0.826 | 0.788 | 0.857 | 0.832 |
| 2 | 10 | 0.080 | 0.757 | 0.757 | 0.719 | 0.748 | 0.814 | 0.781 |
| 2 | 10 | 0.100 | 0.757 | 0.757 | 0.749 | 0.748 | 0.814 | 0.781 |
| 2 | 10 | 0.120 | 0.757 | 0.757 | 0.812 | 0.742 | 0.814 | 0.781 |
### Risk engine (2004-01-05 to 2023-12-29, portfolio {'SPY': 0.6, 'IEF': 0.4})

| method | conf | n | expected | exceptions | rate | kupiec_p | indep_p | cc_p | es_ratio | es_mean_dev | es_test_p | avg_var | es_test_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| historical | 0.950 | 4,278 | 213.900 | 245 | 0.057 | 0.033 | 0.000 | 0.000 | 1.073 | 0.096 | 0.009 | 0.010 | 0.055 |
| normal_ewma | 0.950 | 4,278 | 213.900 | 233 | 0.054 | 0.186 | 0.343 | 0.267 | 1.153 | 0.191 | 0.000 | 0.010 | 0.002 |
| student_t_ewma | 0.950 | 4,278 | 213.900 | 258 | 0.060 | 0.003 | 0.702 | 0.010 | 1.022 | 0.061 | 0.015 | 0.009 | 0.075 |
| historical | 0.990 | 4,278 | 42.800 | 80 | 0.019 | 0.000 | 0.000 | 0.000 | 1.044 | 0.064 | 0.122 | 0.019 | 0.489 |
| normal_ewma | 0.990 | 4,278 | 42.800 | 97 | 0.023 | 0.000 | 0.096 | 0.000 | 1.158 | 0.188 | 0.001 | 0.014 | 0.005 |
| student_t_ewma | 0.990 | 4,278 | 42.800 | 70 | 0.016 | 0.000 | 0.006 | 0.000 | 0.964 | -0.002 | 0.953 | 0.016 | 1.000 |
| fhs_gjr_garch | 0.950 | 4,278 | 213.900 | 233 | 0.054 | 0.186 | 0.504 | 0.334 | 0.964 | -0.006 | 0.778 | 0.010 | 1.000 |
| fhs_gjr_garch | 0.990 | 4,278 | 42.800 | 50 | 0.012 | 0.280 | 0.022 | 0.041 | 0.986 | 0.028 | 0.508 | 0.016 | 1.000 |

Basel traffic light, 99% VaR (share of rolling 250-day windows):

| method | basel_green | basel_yellow | basel_red |
|---|---|---|---|
| historical | 0.603 | 0.238 | 0.159 |
| normal_ewma | 0.235 | 0.708 | 0.057 |
| student_t_ewma | 0.630 | 0.361 | 0.009 |
| fhs_gjr_garch | 0.815 | 0.185 | 0.000 |

Portfolio metrics:

| index | value |
|---|---|
| ann_return | 0.077 |
| ann_vol | 0.109 |
| sharpe | 0.597 |
| max_drawdown | -0.314 |
| beta_to_market | 0.556 |
| corr_to_market | 0.971 |
| hist_var_95 | 0.010 |
| hist_es_95 | 0.016 |
| hist_var_99 | 0.020 |
| hist_es_99 | 0.029 |

Historical replays:

| scenario | days | portfolio_return | portfolio_max_dd | portfolio_worst_day | market_return | market_max_dd |
|---|---|---|---|---|---|---|
| gfc_2008 | 58 | -0.242 | -0.242 | -0.056 | -0.411 | -0.411 |
| covid_2020 | 24 | -0.189 | -0.191 | -0.057 | -0.334 | -0.337 |
| rates_2022 | 196 | -0.205 | -0.205 | -0.030 | -0.241 | -0.245 |

Stress scenarios:

- Beta-scaled equity shock (-20%): portfolio -11.11% (betas {'SPY': 1.0, 'IEF': -0.11})
- Joint shock `stock_bond_selloff` {'SPY': -0.2, 'IEF': -0.1}: portfolio -16.00%
- Joint shock `flight_to_quality` {'SPY': -0.2, 'IEF': 0.05}: portfolio -10.00%
- Gaussian 1-day 99%: baseline VaR 1.59% / ES 1.82%; stressed VaR 3.69% / ES 4.23%
- GJR-GARCH Monte Carlo (100,000 paths, 10-day) from 2023-12-29: VaR99 3.87%, ES99 4.87% (1.88 s)
## 6. Multiple testing disclosure

| model | fits | configs |
|---|---|---|
| hist_gb | 44 | 4 |
| logit_tuned | 33 | 3 |
| random_forest | 44 | 4 |

Hyperparameter configurations were tuned only inside training windows. Formal comparisons were Holm-adjusted within pre-declared families; the GARCH family and the quantile robustness run were added after first results were seen and are labeled as such.
## 7. Findings and recommendations

| id | severity | finding | recommendation |
|---|---|---|---|
| F-01 | Medium | The share of elevated-volatility days ranges from 1.6% to 47.4% across test years because the label is relative to a trailing threshold; pooled metrics and calibration scores are therefore unstable. | Report fold-averaged metrics (done); consider threshold-relative features or a longer threshold window as future work, confirmed on untouched data. |
| F-02 | Medium | No machine-learning model is significantly better than a one-feature VIX model at ranking elevated-volatility days. | Present the ML contribution as calibration and breadth, not ranking superiority; keep the VIX benchmark in all comparisons. |
| F-03 | Medium | The H1 result (ML beats HAR) holds under the primary label but not under the quantile-0.90 robustness label. | Describe H1 as supported only under the primary definition. |
| F-04 | Medium | Under the fixed 20% volatility label, the VIX-only model ranks elevated-volatility days significantly better than `hist_gb`, `random_forest` (PR-AUC, Holm-adjusted). | Do not describe these models as improving on the benchmark's ranking; report the result as dependent on the label definition. |
| F-05 | Low | ECE of the no-skill model (0.130) lies within the range of the real models (0.121 to 0.164); ECE is not discriminating at this sample size. | Rely on Brier score and log loss for probability quality; keep reliability tables as diagnostics only. |
| F-06 | Medium | The model-driven overlay's Sharpe advantage over every baseline is statistically indistinguishable from zero (Holm-adjusted). | Do not claim the model improves the decision; report the drawdown reduction and its sensitivity to execution lag and costs as descriptive findings. |
| F-07 | Medium | At the base lag and cost, the EWMA baseline's best target-volatility setting (Sharpe 0.826) is within 0.05 of the model rule (0.857). | Present baseline comparisons across target volatilities, not at a single setting. |
| F-08 | High | At 99% VaR these methods are rejected by the Kupiec test: `historical`, `normal_ewma`, `student_t_ewma`. | Do not use the rejected methods for 99% limits without a multiplier or recalibration. |
| F-09 | Low | `fhs_gjr_garch` passes Kupiec at 99% but its exceptions cluster (independence p = 0.022). | Monitor exception clustering; consider a shorter re-estimation interval. |
| F-10 | High | `normal_ewma` understates expected shortfall at 99%: on exception days realized loss averages +18.8% versus its predicted ES (bootstrap p = 0.001, Holm-adjusted across all methods and levels 0.005). | Do not use this method's ES for capital or limits without a scaling factor. |
| F-11 | Medium | The portfolio's loss in a 20% equity shock ranges from -16.0% to -10.0% depending only on bond behavior, versus -11.1% under the beta-scaled scenario. | Report joint-shock scenarios alongside historical replays; do not rely on average betas for diversification claims. |
| F-12 | Low | 11 hyperparameter configurations (121 inner-CV fits) and 33 formal comparisons were run. | Treat borderline p-values as suggestive; the holdout is the confirmatory test. |
| F-13 | Medium | These models are overconfident (calibration slope interval entirely below 1): `hist_gb`, `logit_full`, `logit_tuned`. | Do not publish their probabilities as probabilities without recalibration fitted inside training windows; rank-based use is unaffected. |
| F-14 | Medium | Within calm-market days no model shows demonstrated ranking skill (every ROC-AUC interval includes 0.5 or lies below it); pooled skill may largely come from separating calm from stressed periods. | Describe the signal as a regime-level risk indicator; do not claim day-to-day discrimination in calm markets. |
| F-15 | Low | The drift monitor cannot reliably detect a shift in: `t10y2y_level`, `cpi_yoy`. | Cover these through data-quality and staleness checks and manual review; do not read their silence as stability. |
| F-16 | Low | H1 holds on the holdout for random_forest only (development: logit_tuned, random_forest). | Claim H1 only for the models that hold in both periods. |
| F-17 | Medium | H4 (ML beats GJR-GARCH (added after first results; own family)) was supported in development but is not supported on the untouched holdout. | Do not present H4 as a confirmed result; report it as development-only evidence. |
| F-18 | High | On the holdout, Kupiec rejects at 99% VaR: `normal_ewma`. | Do not use the rejected methods for 99% limits without a multiplier or recalibration. |
| F-19 | Low | On the holdout, `fhs_gjr_garch` (13 exceptions against 7.3 expected, Kupiec p = 0.055) at 99% is close to rejection. | Watch the exception count; the holdout is too short to separate a real shift from noise. |
| F-20 | High | On the holdout, expected shortfall is understated by `normal_ewma` at 95% (Holm-adjusted bootstrap p < 0.05). | Do not use these methods' ES for capital or limits without a scaling factor. |
| F-21 | Low | Price data come from an unofficial vendor with no redistribution rights. | Replace the Yahoo adapter with a licensed source before any public deployment. |
## 8. Limitations and ongoing monitoring

**Limitations**

- Independence is simulated: the developer wrote the models and this report. A production validation would use a separate team.
- Results rest on one index and about eleven test years; wide confidence intervals are the honest uncertainty.
- Several tests were run (see Section 6); borderline p-values should be read as suggestive.
- The 2024+ holdout is short (2024-01-02 to 2026-11-23, 2.9 years), so its intervals are wide and its tests have limited power; the per-fold counts of elevated days and the expected number of VaR exceptions are in Section 9.
- Yahoo Finance is an unofficial source with no redistribution rights; the adapter interface exists so a licensed source can replace it.

**Monitoring plan**

- **Data quality:** every load runs the documented checks; any blocking failure stops the load and is visible in `ops.dq_check_result`.
- **Input drift:** `riskplatform monitor` on every data refresh and at least weekly: a Kolmogorov-Smirnov distance per feature against the training period (flagged above the 95th percentile of the same statistic over random reference windows) plus a training-range check; review when at least 25% of features flag. Features the monitor cannot see shifting (listed as blind below) are covered by data-quality and staleness checks and manual review.
- **Prediction drift:** monitor the mean and spread of predicted probabilities against the training distribution.
- **Performance:** rolling 250-day Brier score and PR-AUC against the HAR and VIX benchmarks; investigate if the model falls behind a benchmark it previously beat.
- **Calibration:** reliability table refreshed quarterly; recalibrate or retrain if systematic over- or under-prediction persists.
- **VaR/ES:** track exceptions weekly; a Basel yellow zone triggers review, red triggers method change.
- **Retraining:** annually (each January) with the same purged procedure; any methodology change re-opens this validation.

**Input-drift monitoring**

- Latest window 2026-06-03 to 2026-12-01 (126 days) against the training period 2006-01-03 to 2023-12-29: status `ok`; 1 of 25 features flagged (4%); review at 25%. About 5% of features (1.2 of 25) are expected to be flagged by chance when nothing has changed.
- `sector_avgcorr_21d` flagged: KS 0.80 against a threshold of 0.66, 8.7% of days outside the training range; mean shift -2.4 sd.
- The monitor lacks power (below 80%) to detect a 2-sd shift in: `t10y2y_level` (up 67%, down 58%), `cpi_yoy` (up 23%, down 80%).
- Over development years the review threshold would have been reached in wf_2017 (40%), wf_2022 (32%); in the other 9 years at most 3 of 25 features were flagged.
- The latest window is 1 business day old (limit 5).

Most-shifted features in the latest window:

| feature | ks | ks_null_p95 | share_outside_range | mean_shift_sd | power_up | power_down | flagged |
|---|---|---|---|---|---|---|---|
| sector_avgcorr_21d | 0.804 | 0.657 | 0.087 | -2.354 | 0.950 | 0.883 | 1 |
| cpi_yoy | 0.733 | 0.935 | 0.000 | 0.518 | 0.233 | 0.800 | 0 |
| t10y2y_level | 0.665 | 0.917 | 0.000 | -0.751 | 0.667 | 0.583 | 0 |
| sector_dispersion_1d | 0.428 | 0.487 | 0.000 | 0.862 | 1.000 | 1.000 | 0 |
| rv_63d | 0.327 | 0.777 | 0.000 | -0.336 | 1.000 | 0.983 | 0 |
| drawdown_252d | 0.301 | 0.803 | 0.000 | 0.437 | 0.983 | 1.000 | 0 |
| vix_level | 0.299 | 0.760 | 0.000 | -0.216 | 1.000 | 1.000 | 0 |
| dff_chg_21d | 0.268 | 0.611 | 0.000 | 0.163 | 0.950 | 0.950 | 0 |

How often the monitor fires on development years (each test year against its own training window):

| fold | n_days | n_shifted | n_out_of_range | n_flagged | share_flagged | share_blind |
|---|---|---|---|---|---|---|
| wf_2013 | 252 | 1 | 0 | 1 | 0.04 | 0.04 |
| wf_2014 | 252 | 1 | 2 | 3 | 0.12 | 0.04 |
| wf_2015 | 252 | 1 | 0 | 1 | 0.04 | 0.04 |
| wf_2016 | 252 | 0 | 0 | 0 | 0.00 | 0.08 |
| wf_2017 | 251 | 10 | 6 | 10 | 0.40 | 0.08 |
| wf_2018 | 251 | 0 | 0 | 0 | 0.00 | 0.08 |
| wf_2019 | 252 | 1 | 0 | 1 | 0.04 | 0.08 |
| wf_2020 | 253 | 0 | 3 | 3 | 0.12 | 0.04 |
| wf_2021 | 252 | 1 | 1 | 2 | 0.08 | 0.04 |
| wf_2022 | 251 | 7 | 2 | 8 | 0.32 | 0.08 |
| wf_2023 | 250 | 2 | 1 | 2 | 0.08 | 0.08 |

**How to read this**

- The shift flag uses the KS distance, thresholded at the 95th percentile of the same statistic over random contiguous reference windows of the same length; about 5% of features would be flagged by chance if nothing changed.
- A feature is also flagged when its share of window days outside the training min-max reaches the configured range_share (the models extrapolate there).
- PSI is reported but not used to flag: it is capped, and for persistent features its threshold sat at the cap.
- `blind_features` lists features whose power to detect a shift of probe_sd reference standard deviations, up or down, is below probe_power on typical historical windows; the test does not depend on today's values.
- Status describes the latest window only; `data_stale` says whether that window is recent enough to trust.
- alert_share, range_share and probe settings are policy choices set in config, not tuned on results. Only features are examined, never labels or outcomes, and nothing here changes any model.
## 9. Final holdout results

**Outcome (rule-generated from the tables below, which were recomputed from the saved holdout predictions and match the frozen record):**

- **H1** (ML beats HAR-logit (fold-mean PR-AUC)): holdout Supported: random_forest; development Supported: logit_tuned, random_forest; same verdict.
- **H2** (ML beats VIX-only (fold-mean PR-AUC)): holdout Not supported; development Not supported; same verdict.
- **H4** (ML beats GJR-GARCH (added after first results; own family)): holdout Not supported; development Supported: logit_tuned; **different verdict.**
- **H3** (model overlay beats EWMA overlay on net Sharpe): holdout Not supported (Sharpe diff +0.175, 95% CI -0.043 to +0.415, Holm p 0.450); development Not supported (Sharpe diff +0.089, 95% CI -0.063 to +0.249, Holm p 0.762); same verdict.
- Log loss against the VIX-only model (Diebold-Mariano, Holm-adjusted): significantly better models on the holdout: `random_forest`; in development: `random_forest`.
- Overlay on the holdout (net of costs): highest net Sharpe is `buy_hold` (0.743); `model_random_forest` 0.617, max drawdown -11.1% against -18.8% for buy-and-hold (net Sharpe 0.743).
- VaR on the holdout (727 days; about 7.3 exceptions expected at 99%): methods rejected by Kupiec at 99%: `normal_ewma`. Close to rejection (p < 0.10): `fhs_gjr_garch` (13 exceptions, p = 0.055). Expected shortfall understated (Holm-adjusted bootstrap p < 0.05): `normal_ewma` at 95% (realized loss +30.4% above predicted on exception days, p = 0.042).

*Run (UTC): 2026-12-02T22:21:11+00:00  |  freeze_id: `d420fbb170130e513dc6c55d97fc2ff1a882de6d6c3bbb2080e487c3f64d5faa`  |  freeze commit: `6c88fbe8e6599ed75befa3ea5e8180000a4e619a`*
*Holdout: 2024-01-02 to 2026-11-23; evaluated exactly once.*

Every table below was specified before the holdout was evaluated. Nothing was tuned, selected, or changed after seeing these numbers. See the freeze manifest for the exact code, configuration, and model definitions.

### Pre-declared hypotheses

- **H1** Best ML models beat the HAR-logit benchmark on fold-averaged PR-AUC (Holm-adjusted, 95% block bootstrap).
- **H2** Best ML models beat the VIX-only benchmark on fold-averaged PR-AUC.
- **H3** A model-driven exposure overlay (random forest primary) improves net Sharpe versus the trailing-volatility (EWMA) overlay, 5 bps costs, 2-day execution lag.
- **H4** ML models beat the GJR-GARCH benchmark (added after the walk-forward results were seen; reported as its own family).

### Power: elevated-volatility days per holdout fold

```
         elevated_days  days
fold                        
ho_2024             54   252
ho_2025             54   239
ho_2026             58   220
```

Few elevated days per fold means wide intervals; read the tests with that in mind.

### Fold-averaged classification metrics (primary)

```
                   pr_auc  roc_auc   brier  log_loss     ece  folds_beat_har
model                                                                       
random_forest      0.6147   0.7982  0.1405    0.4444  0.1042               3
hist_gb            0.6062   0.7887  0.1404    0.4467  0.1049               3
garch_logit        0.5968   0.7660  0.1509    0.4709  0.1385               3
vix_logit          0.5632   0.7681  0.1599    0.4921  0.1241               2
logit_tuned        0.5592   0.7698  0.1435    0.4527  0.0752               2
logit_full         0.5487   0.7810  0.1455    0.4566  0.0866               2
har_logit          0.5161   0.7095  0.1551    0.4906  0.0794               0
persistence_logit  0.5065   0.7138  0.1599    0.4982  0.1059               1
prevalence         0.2346   0.5000  0.1798    0.5455  0.0189               0
```

### Pre-declared comparisons: ML vs HAR / VIX (Holm-adjusted)

```
           model         vs  pr_auc_diff  ci_low  ci_high  p_boot  logloss_diff    p_dm  p_boot_holm  p_dm_holm
0    logit_tuned  har_logit       0.0431 -0.0159   0.1457   0.160       -0.0367  0.0925        0.640     0.1851
1    logit_tuned  vix_logit      -0.0040 -0.0677   0.0574   0.752       -0.0387  0.1161        0.752     0.1851
2        hist_gb  har_logit       0.0901  0.0212   0.1808   0.014       -0.0424  0.0448        0.070     0.1343
3        hist_gb  vix_logit       0.0429 -0.0264   0.0950   0.226       -0.0445  0.0136        0.640     0.0544
4  random_forest  har_logit       0.0987  0.0426   0.1769   0.001       -0.0449  0.0033        0.006     0.0167
5  random_forest  vix_logit       0.0515 -0.0216   0.1021   0.212       -0.0470  0.0006        0.640     0.0037
```

### ML vs GARCH (own family)

```
           model           vs  pr_auc_diff  ci_low  ci_high  p_boot  logloss_diff    p_dm  p_boot_holm  p_dm_holm
0    logit_tuned  garch_logit      -0.0376 -0.1113   0.0384   0.358       -0.0180  0.4108          1.0     0.4108
1        hist_gb  garch_logit       0.0093 -0.0653   0.0676   0.742       -0.0237  0.1612          1.0     0.3224
2  random_forest  garch_logit       0.0179 -0.0380   0.0567   0.526       -0.0262  0.0078          1.0     0.0233
```

### Decision-level overlay (net of costs)

```
                     ann_return  ann_vol  sharpe  max_drawdown  calmar  cvar95_daily  avg_exposure  turnover_per_year
buy_hold                 0.1636   0.1625  0.7432       -0.1876  0.8722       -0.0234        1.0000             0.3554
static_matched           0.1422   0.1314  0.7432       -0.1529  0.9296       -0.0189        0.8087             0.2874
ewma_vol_target          0.0901   0.1096  0.4419       -0.1184  0.7611       -0.0171        0.7737             5.9091
vix_target               0.0912   0.0803  0.5803       -0.0915  0.9965       -0.0121        0.5926             8.2381
model_random_forest      0.1098   0.1071  0.6169       -0.1108  0.9915       -0.0163        0.8087            10.3749
model_logit_tuned        0.1094   0.0974  0.6645       -0.0992  1.1032       -0.0150        0.7535            12.1376
```

#### Sharpe differences vs baselines

```
                                     sharpe_diff  ci_low  ci_high  p_boot  p_holm
model_rule          vs                                                           
model_random_forest buy_hold             -0.1263 -0.4324   0.1342   0.246   0.492
                    ewma_vol_target       0.1749 -0.0430   0.4145   0.150   0.450
                    vix_target            0.0366 -0.1019   0.1812   0.648   0.648
model_logit_tuned   buy_hold             -0.0788 -0.5441   0.2714   0.538   1.000
                    ewma_vol_target       0.2225 -0.1190   0.5573   0.230   0.690
                    vix_target            0.0841 -0.1914   0.3036   0.568   1.000
```

#### Net Sharpe across lag / cost / target-volatility settings

```
    lag  cost_bps  target_vol  buy_hold  static_matched  ewma_vol_target  vix_target  model_random_forest  model_logit_tuned
0     1         0        0.08     0.753           0.753            0.462       0.611                0.642              0.746
1     1         0        0.10     0.753           0.753            0.499       0.611                0.642              0.746
2     1         0        0.12     0.753           0.753            0.588       0.611                0.642              0.746
3     1         2        0.08     0.753           0.753            0.450       0.590                0.622              0.721
4     1         2        0.10     0.753           0.753            0.488       0.590                0.622              0.721
5     1         2        0.12     0.753           0.753            0.581       0.590                0.622              0.721
6     1         5        0.08     0.752           0.752            0.431       0.558                0.593              0.683
7     1         5        0.10     0.752           0.752            0.471       0.558                0.593              0.683
8     1         5        0.12     0.752           0.752            0.570       0.559                0.593              0.683
9     1        10        0.08     0.751           0.751            0.400       0.506                0.544              0.619
10    1        10        0.10     0.751           0.751            0.444       0.506                0.544              0.619
11    1        10        0.12     0.751           0.751            0.553       0.506                0.544              0.619
12    2         0        0.08     0.744           0.744            0.462       0.632                0.665              0.727
13    2         0        0.10     0.744           0.744            0.469       0.632                0.665              0.727
14    2         0        0.12     0.744           0.744            0.524       0.632                0.665              0.727
15    2         2        0.08     0.744           0.744            0.449       0.611                0.646              0.702
16    2         2        0.10     0.744           0.744            0.458       0.611                0.646              0.702
17    2         2        0.12     0.744           0.744            0.517       0.612                0.646              0.702
18    2         5        0.08     0.743           0.743            0.431       0.580                0.617              0.664
19    2         5        0.10     0.743           0.743            0.442       0.580                0.617              0.664
20    2         5        0.12     0.743           0.743            0.507       0.581                0.617              0.664
21    2        10        0.08     0.742           0.742            0.401       0.529                0.568              0.602
22    2        10        0.10     0.742           0.742            0.415       0.529                0.568              0.602
23    2        10        0.12     0.742           0.742            0.490       0.530                0.568              0.602
```

### VaR / ES backtest on the holdout

```
           method  conf    n  expected  exceptions    rate  kupiec_p  indep_p    cc_p  es_ratio  es_mean_dev  es_test_p  avg_var  es_test_p_holm
0      historical  0.95  727      36.4          38  0.0523    0.7804   0.1794  0.3906    1.0301       0.0511     0.5316   0.0096          1.0000
1     normal_ewma  0.95  727      36.4          33  0.0454    0.5628   0.6505  0.7633    1.2886       0.3035     0.0052   0.0094          0.0420
2  student_t_ewma  0.95  727      36.4          40  0.0550    0.5408   0.3413  0.5274    1.1024       0.1171     0.1197   0.0089          0.7183
3      historical  0.99  727       7.3          10  0.0138    0.3357   0.1216  0.1898    1.0352       0.0907     0.5199   0.0164          1.0000
4     normal_ewma  0.99  727       7.3          16  0.0220    0.0050   0.3580  0.0127    1.2681       0.2919     0.0122   0.0133          0.0857
5  student_t_ewma  0.99  727       7.3          12  0.0165    0.1069   0.1866  0.1140    1.0913       0.0995     0.2137   0.0149          1.0000
6   fhs_gjr_garch  0.95  727      36.4          35  0.0481    0.8172   0.5500  0.8144    1.0509       0.0965     0.2052   0.0094          1.0000
7   fhs_gjr_garch  0.99  727       7.3          13  0.0179    0.0545   0.2244  0.0753    1.0375       0.0832     0.3247   0.0152          1.0000
```

Low power: at 99% only about 7.3 exceptions are expected, so these tests can reject only gross miscalibration.
## 10. Conclusion

The process controls (point-in-time data, purged walk-forward validation, a frozen single-use holdout, and multiple-testing discipline) are sound for the stated research purpose. The substantive results above, including their negative and fragile elements, define what may be claimed. The model is not approved for production decision-making.
