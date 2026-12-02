# Model Development Document

*Generated 2026-12-02T19:19:59+00:00 UTC from the database and code at commit `5653f11a12`; freeze `3c28bc8ea8ad` (commit `1b204dda0b`). Every number below is produced by code from stored results.*

## 1. Purpose and intended use
- **Core question:** can public market and economic data forecast periods of elevated S&P 500 volatility, and does that forecast improve a risk-management decision beyond established benchmarks?
- **Intended use:** research and demonstration of a point-in-time, leakage-controlled modeling process. Outputs are decision support, not automated decisions.
- **Not intended for:** capital, regulatory, pricing or trading use; multi-asset conclusions (Tier 1 studies one index).
## 2. Data
| group | tickers |
|---|---|
| indices | ^GSPC, ^VIX, ^IXIC, ^DJI |
| etfs | SPY, QQQ, DIA, TLT, IEF, SHY, LQD, HYG |
| sectors | XLF, XLK, XLE, XLV, XLY, XLP, XLI, XLU, XLB |

Economic series (FRED / ALFRED):

| series | description | frequency | availability |
|---|---|---|---|
| DFF | Effective federal funds rate | daily | rule lag: one US-federal business day |
| DGS10 | 10-year Treasury constant maturity | daily | rule lag: one US-federal business day |
| DGS2 | 2-year Treasury constant maturity | daily | rule lag: one US-federal business day |
| T10Y2Y | 10-year minus 2-year Treasury spread | daily | rule lag: one US-federal business day |
| UNRATE | Unemployment rate | monthly | ALFRED vintages (value known on each date) |
| CPIAUCSL | CPI, all urban consumers, seasonally adjusted | monthly | ALFRED vintages (value known on each date) |
- **Coverage:** prices 2004-01-02 to 2026-12-01; modeling sample starts 2006-01-01; walk-forward test years 2013-2023; final holdout from 2024-01-01.
- **Point-in-time policy:** revised monthly series (unemployment, CPI) are read through vintage tables so each date sees only the value published and current on that date; daily series are available one US-federal business day after observation. All macro reads go through `macro.latest_known_as_of` or its vectorized mirror, which is tested against a brute-force reference.
- **Vendor:** prices come from Yahoo Finance through an adapter interface (development use only; its terms do not permit redistribution, so a licensed source must replace it before any public deployment).
### Data-quality controls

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

## 3. Target definition

For day *t*, forward realized volatility over the next 5 trading days is
`RV_fwd(t) = sqrt(252/5 * sum_(i=1..5) r_(t+i)^2)` on `^GSPC` log returns. The label is 1 when
`RV_fwd(t)` exceeds the 80% quantile of the previous 252 **fully observed** `RV_fwd` values.
A value `RV_fwd(s)` is only known once day *s*+5 has closed, so the threshold at *t* uses `s <= t-5`; using
`s <= t` would leak future information. Each label records `label_known_date`, so training queries can exclude labels that were not yet known.
## 4. Features

All features use information through the close of day *t* only.

| feature | group | lookback_days | definition | set |
|---|---|---|---|---|
| ret_1d | returns | 1 | ln(C_t / C_{t-1}) | base |
| ret_5d | returns | 5 | ln(C_t / C_{t-5}) | base |
| ret_21d | returns | 21 | ln(C_t / C_{t-21}) | base |
| ret_63d | returns | 63 | ln(C_t / C_{t-63}) | base |
| rv_5d | backward_vol | 5 | sqrt(252 * mean(r^2, 5)) | base |
| rv_21d | backward_vol | 21 | sqrt(252 * mean(r^2, 21)) | base |
| rv_63d | backward_vol | 63 | sqrt(252 * mean(r^2, 63)) | base |
| semidev_21d | downside | 21 | sqrt(252 * mean(min(r,0)^2, 21)) | base |
| drawdown_252d | downside | 252 | C_t / max(C, 252) - 1 | base |
| parkinson_21d | range_vol | 21 | sqrt(252/(4 ln2) * mean(ln(H/L)^2, 21)) | base |
| garman_klass_21d | range_vol | 21 | sqrt(252 * mean(0.5 ln(H/L)^2 - (2 ln2 - 1) ln(C/O)^2, 21)) | base |
| vix_level | implied_vol | 0 | VIX_t | base |
| vix_chg_1d | implied_vol | 1 | VIX_t - VIX_{t-1} | base |
| vix_chg_5d | implied_vol | 5 | VIX_t - VIX_{t-5} | base |
| vrp_proxy | implied_vol | 21 | VIX_t/100 - rv_21d | base |
| spy_volume_ratio_21d | volume | 21 | ln(V_t / mean(V, 21)) | base |
| dff_chg_21d | rates | 21 | DFF_known_t - DFF_known_{t-21} | base |
| dgs10_chg_5d | rates | 5 | DGS10_known_t - DGS10_known_{t-5} | base |
| dgs10_chg_21d | rates | 21 | DGS10_known_t - DGS10_known_{t-21} | base |
| dgs2_chg_5d | rates | 5 | DGS2_known_t - DGS2_known_{t-5} | base |
| t10y2y_level | rates | 0 | T10Y2Y_known_t | base |
| unrate_chg_1m | macro | 0 | UNRATE_latest - UNRATE_prev (same snapshot) | base |
| cpi_yoy | macro | 0 | CPI_latest / CPI_12m_earlier - 1 (same snapshot) | base |
| sector_dispersion_1d | cross_section | 1 | std_i(r_i,t) | base |
| sector_avgcorr_21d | cross_section | 21 | mean_{i<j} corr(r_i, r_j; 21) | base |
| hyg_lqd_chg_5d | credit | 5 | ln(HYG/LQD)_t - ln(HYG/LQD)_{t-5} | extended |

## 5. Models and statistical methodology

The ladder runs from a no-skill baseline through established volatility benchmarks to machine-learning models, so any
claimed improvement is measured against something hard to beat.

| model | family | n_features | hyperparameters |
|---|---|---|---|
| garch_logit | garch | 0 | {"model":"GJR-GARCH(1,1) Gaussian QMLE","horizon":5,"calibration":"logistic on log annualized forecast volatility"} |
| har_logit | har | 3 | {"C":1.0,"penalty":"l2"} |
| hist_gb | gradient_boosting | 25 | {"grid":{"max_depth":[2,3],"learning_rate":[0.03,0.1]},"inner_metric":"log_loss","inner_val_years":3} |
| logit_full | logistic | 25 | {"C":1.0,"penalty":"l2"} |
| logit_tuned | logistic | 25 | {"grid":{"C":[0.01,0.1,1.0]},"inner_metric":"log_loss","inner_val_years":3} |
| persistence_logit | persistence | 1 | {"C":1.0,"penalty":"l2"} |
| prevalence | prevalence | 0 | {} |
| random_forest | random_forest | 25 | {"grid":{"max_depth":[4,8],"min_samples_leaf":[20,50]},"inner_metric":"log_loss","inner_val_years":3} |
| vix_logit | vix | 1 | {"C":1.0,"penalty":"l2"} |

**Tuning.** Hyperparameters are chosen only inside each training window with expanding, purged inner cross-validation validating
on each of the last three calendar years; the inner metric is log loss. Every configuration tried is logged to `ml.model_trial`.
Strictly positive volatility inputs are log-transformed; standardization is fit on training data only.

**Primary metric.** Fold-averaged PR-AUC (each test year weighted equally). Secondary: ROC-AUC, Brier score, log loss, ECE. This was
adopted after the first benchmark results showed pooled metrics mix within-year ranking with year-to-year base-rate shifts; the change is logged as a post-hoc decision.

**Inference.** Paired stationary block bootstrap (expected block length 20) for fold-averaged PR-AUC differences,
Diebold-Mariano tests on log loss with a Bartlett HAC variance (lag horizon-1) and the Harvey-Leybourne-Newbold correction, and Holm adjustment within each pre-declared family.
## 6. Validation design

- **Walk-forward:** expanding window, retrained each January; a training row is eligible only if its label was known before the test year began (this purges the 5-day overlap).
- **Final holdout** (2024-01-01 onward): removed from the data before any experiment code runs. The design is frozen with a manifest of code hashes, configuration, model definitions and a data fingerprint; the holdout command refuses to run if anything differs, and refuses to run twice.
- **Hypotheses H1-H4** were declared before the tests were run (H4, the GARCH comparison, was added after the first results and is reported as its own family).
## 7. Decision-level evaluation

A position decided at the close of day *t* is applied to the return of day *t*+2. Exposure rules: buy-and-hold; EWMA volatility targeting
(lambda 0.94); VIX targeting; a probability rule `exposure = 1 - p` from the primary model (`random_forest`) and the secondary (`logit_tuned`); and a constant exposure matched to the primary rule's average.
Target volatility 10%, costs 5 bps per unit of turnover (sensitivity [0, 2, 5, 10]), no leverage; idle capital earns the fed funds rate known before the day. Evaluated on SPY.
## 8. Risk engine

Portfolio `{'SPY': 0.6, 'IEF': 0.4}` (daily rebalanced). One-day VaR and Expected Shortfall at [0.95, 0.99] by four methods: historical simulation (500-day window),
normal and Student-t (5 d.f.) with EWMA volatility, and GJR-GARCH filtered historical simulation (re-estimated each January on prior data only).
Backtests: Kupiec proportion-of-failures, Christoffersen independence and conditional coverage, Basel traffic-light zones over rolling 250-day windows, and an ES ratio.
Stress: historical replays, a beta-scaled equity shock, explicit joint shocks, a stressed covariance (volatility and correlation), and a GJR-GARCH Monte Carlo.
## 9. Implementation

- **Architecture:** compute offline, serve precomputed. Batch jobs write versioned results to PostgreSQL; a read-mostly API serves precomputed rows.
- **Schemas:** `ref`, `raw` (immutable vendor pulls with payload hashes), `mkt`, `macro` (vintages with an exclusion constraint against overlapping validity), `feat`, `ml` (labels, model versions, predictions, evaluations, trials), `ops` (pipeline runs, data-quality results).
- **Integrity:** idempotent upserts, database CHECK constraints (including finite feature values), data-quality gates that fail loudly, one transaction per ticker.
- **Reproducibility:** every model version records its training window, hyperparameters, data hash and git commit; the freeze manifest fixes the final design.
- **Commands:** `load-prices`, `load-macro`, `build-features`, `build-labels`, `walk-forward`, `compare`, `overlay`, `risk`, `freeze`, `holdout`, `report`.
## 10. Assumptions and known limitations

- A single index is studied; conclusions do not transfer to individual assets or other markets without new evidence.
- Overlapping five-day labels make observations dependent; block bootstrap and HAC variance address this, but effective sample sizes are smaller than row counts suggest.
- The label is defined relative to a trailing threshold, so the share of elevated days varies strongly between years; calibration metrics such as ECE are noisy at about 250 observations per fold.
- Vendor price data can be restated; results moved slightly across data pulls, more for tree models on the sparser label (see issue D-08 in the validation report).
- Transaction costs are a flat basis-point charge on turnover; market impact, financing and taxes are ignored.
- The Monte Carlo and filtered historical simulation assume the fitted GJR-GARCH dynamics are stable between yearly re-estimations.
- The final holdout was designed before it was touched, but the design followed the walk-forward results, so it is clean only with respect to choices made after the freeze.
