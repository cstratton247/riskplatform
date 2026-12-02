# Interview preparation: Financial Risk & Predictive Analytics Platform

Numbers below come from your runs on 2026-10-10 (after the data refresh). Before the interview, open
`docs/generated/validation_report.md` and confirm any number you plan to quote. If a number differs, trust the report.

---

## 1. The 60-second pitch (say it out loud twice)

> "I wanted to find out whether public market and economic data can forecast periods of elevated equity volatility,
> and, more importantly, whether that forecast improves a risk decision beyond things a risk team already has: a
> HAR model, a GARCH model, and the VIX. I built the whole pipeline: point-in-time data in PostgreSQL, 26 features,
> a benchmark ladder, purged walk-forward validation with proper significance tests, a decision-level backtest net of
> costs, and a VaR/Expected Shortfall engine with Kupiec, Christoffersen and Basel backtests.
> The honest finding is mixed. The extra features beat HAR at ranking risky days, but nothing I tried significantly beat
> the VIX. A random forest gave the best-calibrated probabilities, and a plain GARCH model nearly matched it. The model-driven
> overlay cut the COVID drawdown sharply, but its Sharpe advantage wasn't statistically significant. I treated those
> negative results as the finding, and I froze the design before touching my final holdout."

Why this works: it leads with the question, shows you know the real benchmarks, and volunteers the weak parts before they are found.

---

## 2. The architecture in 30 seconds

```
Yahoo (dev adapter) + FRED/ALFRED  ->  Python ETL with data-quality gates  ->  PostgreSQL
   (raw pulls kept with hashes)         (fails loudly; idempotent upserts)     ref / raw / mkt / macro / feat / ml / ops / serve
                                                                                      |
                 features (26, point-in-time) -> labels (known-by date) -> benchmark ladder + ML -> predictions/evaluations stored
                                                                                      |
              overlay backtest + VaR/ES engine + stress tests  ->  published JSON  ->  read-only FastAPI  ->  Streamlit dashboard
```

Design principle: **compute offline, serve precomputed.** The API only reads stored rows, so requests are fast and
the expensive work (training, bootstrap, backtests) happens in batch.

---

## 3. Headline results (and the honest way to say each)

**Target:** is the next 5-day realized volatility of the S&P 500 above its trailing 252-day 80th percentile?
The threshold uses only past, fully observed values. **Test:** 11 walk-forward years (2013-2023), 2,768 days.

| Model | Fold-avg PR-AUC | Log loss | Brier |
|---|---|---|---|
| prevalence (no skill) | 0.208 | 0.517 | 0.167 |
| persistence | 0.373 | 0.462 | 0.145 |
| HAR | 0.383 | 0.457 | 0.140 |
| GARCH (GJR) | 0.419 | 0.441 | 0.138 |
| random forest | 0.446 | **0.436** | **0.137** |
| VIX only | 0.469 | 0.465 | 0.148 |
| logistic (tuned) | 0.500 | 0.492 | 0.149 |

- **Ranking:** logistic and random forest beat HAR significantly (Holm p = 0.006 and 0.020). **No ML model beat the VIX significantly.**
- **Robustness:** with a stricter 90th-percentile label, the "beats HAR" result no longer survives multiple-testing correction. Say so.
- **Calibration:** random forest has the best Brier and log loss under both definitions. Its log-loss edge over VIX is significant at the 80th percentile (Holm p = 0.005) but not the 90th. GARCH is statistically tied with it (DM p = 0.44).
- **Overlay (net of 5 bps, 2-day execution lag, 2013-2023):** random forest Sharpe 0.857 vs buy-and-hold 0.757, EWMA vol-targeting 0.768, VIX-targeting 0.799. Differences are **not significant** (best Holm p = 0.76). Max drawdown 17.1% vs 33.7% for buy-and-hold. COVID window: -4.3% vs -13.2%.
- **VaR (60/40 SPY/IEF, 2007-2023, 99%):** expected about 43 exceptions. Historical 80, normal-EWMA 97, Student-t 70 (all rejected by Kupiec). **GJR-GARCH filtered historical simulation: 50 (Kupiec p = 0.28), 0% of rolling windows in the Basel red zone, ES ratio 0.99.** Its exceptions show mild clustering (independence p = 0.022).
- **Stress:** the same -20% equity shock costs the 60/40 portfolio between -10% and -16% depending only on what bonds do. In the 2022 replay the portfolio lost 20.5% against a market loss of 24.1%, so bonds did not diversify.

---

## 4. Questions you will probably get

**Why not just split the data randomly?**
Volatility clusters and my labels span five overlapping days. A random split puts the neighbors of every test day in training, so the model memorizes the regime and the score is inflated. I used an expanding walk-forward window and dropped training rows whose label window overlapped the test year (purging).

**How do you know there's no leakage?**
Three layers. (1) By construction: the label threshold uses only values known by day t, macro data is read from vintage tables so the model sees the unemployment rate as first published, not as later revised. (2) By test: a truncation test recomputes every feature with all future data removed and requires identical values; a deliberately leaky feature fails the same test. (3) By process: the 2024+ holdout was removed before any experiment code runs, and the design is frozen with hashes.

**Why does the VIX beat your machine learning?**
The VIX is a market-implied forecast built from option prices, which aggregate far more information than my daily features. That ML ties it at ranking is the expected result, not a failure. What the model adds is calibrated probabilities and a transparent, reproducible pipeline, and I say that plainly.

**So what did the ML actually add?**
Better probability quality (Brier, log loss) than HAR or VIX, and modestly better ranking than HAR. But a simple GARCH model is statistically tied with it on probability quality. If a risk manager asked "should I run this instead of GARCH?", my answer is: not on this evidence.

**Why fold-averaged PR-AUC as the primary metric?**
Elevated days are a minority, so precision-recall is more informative than ROC. Fold-averaging weights each year equally. I switched from pooled to fold-averaged after the first results because pooled scores mixed within-year ranking with year-to-year changes in how many days counted as elevated. That was a post-hoc decision and I logged it as one.

**How did you handle multiple testing?**
Pre-declared hypotheses, Holm correction inside each family, a log of every hyperparameter configuration (121 inner-CV fits across three tuned models), and the GARCH comparison and 90th-percentile run labeled as added after seeing results. I treat borderline p-values as suggestive.

**What do the overlay results mean?**
The rule that cuts exposure when the model sees elevated risk had the best Sharpe and a much smaller COVID drawdown, but with eleven years the interval on the Sharpe difference includes zero. It also did no better than a constant exposure in 2022, a slow decline rather than a shock, and its annual turnover is about 9 (total absolute change in exposure, in portfolio units) versus about 4 for volatility targeting, so costs matter more for it. I present the drawdown reduction as descriptive, not as proof the model improves decisions.

**Which VaR method would you use and why?**
Filtered historical simulation on a GJR-GARCH model. It was the only method not rejected at 99%, because it rescales historical shocks by current volatility, so it adapts when volatility regimes change. Historical simulation lags regime changes and its exceptions clustered; normal-EWMA understates tail severity (its ES ratio was 1.16).

**What is Expected Shortfall and why backtest it?**
The average loss beyond the VaR threshold. VaR says where the tail starts; ES says how bad it is inside. I compare realized losses on exception days with predicted ES; a ratio near 1 means the severity is right.

**Explain Kupiec, Christoffersen and the Basel traffic light.**
Kupiec tests whether the number of VaR exceptions matches the target rate. Christoffersen tests whether exceptions cluster; clustering means the model adapts too slowly. The Basel traffic light counts 99% exceptions over 250 days: 0-4 green, 5-9 yellow, 10 or more red.

**Why is 2022 interesting?**
Stocks and bonds fell together, so the 60/40 portfolio's diversification failed. My beta-scaled stress scenario assumed bonds rise when stocks fall and understated the loss, which is why I added explicit joint-shock scenarios.

**What went wrong while you built it?** (Volunteer this; it shows maturity.)
(1) A pandas upgrade changed `stack()` and stored warm-up gaps as NaN; I caught it because the row count equalled features times days exactly, then added a database constraint. (2) My trading calendar went stale and silently discarded real new trading days; I caught it from identical row counts after a refresh and now the loader extends the calendar and blocks loudly. (3) VIX had two rows on exchange holidays; my quality checks flagged them. (4) Several of my own test expectations were wrong while the code was right, and I verified each against hand calculations.

**What is SR 11-7 and how does your project relate?**
The Fed and OCC guidance on model risk management: conceptual soundness, ongoing monitoring, and outcomes analysis, all subject to effective challenge. I wrote a model development document, an adversarial validation report with rated findings, and a monitoring plan. **Be upfront that the validation is not independent: I wrote both.** A real bank would use a separate team.

**How would you take this to production?**
Replace the unofficial Yahoo source with a licensed one (the adapter interface exists for that), schedule the daily job, add drift monitoring on features and predictions, and re-validate on any methodology change. Compute stays offline and the API serves precomputed rows.

**Is the final holdout real? What are the limits of the freeze?**
The freeze records the commit, code hashes, config, model definitions and a data fingerprint, and the holdout command refuses to run if anything differs or if it has already run. It is an audit trail and a discipline mechanism, not cryptographic protection; someone with database access could cheat. The committed history is the evidence.

**What would you do differently or next?**
Express features relative to the trailing threshold, since the share of elevated days varies from 1.6% to 47% across years and that drifts the base rate; extend to a panel of assets; add a fixed-threshold label; compare against implied-volatility term structure.

**HOLDOUT, fill in one version before you walk in.**
- *Not yet run:* "I froze the design and built the one-shot evaluation, and I deliberately haven't spent it. I'd rather show you the process than a number I'd have to defend after the fact."
- *Run:* "On 2024 onward I got ____ . I reported it as is. It [confirmed / did not confirm] ____ , and with only ____ elevated days the intervals are wide."

---

## 5. Quick glossary (one sentence each)

- **HAR:** regression of future volatility on daily, weekly and monthly past realized volatility.
- **GJR-GARCH:** volatility model where variance depends on past shocks, with extra weight on negative returns, plus persistence.
- **PR-AUC:** area under the precision-recall curve; the baseline equals the positive rate, so 0.21 is no skill here.
- **Calibration:** whether a forecast of 30% really happens about 30% of the time. Brier score and log loss measure it.
- **Purging:** removing training samples whose label window overlaps the test period.
- **Block bootstrap:** resampling in chunks so autocorrelation is preserved; ordinary resampling overstates certainty.
- **Diebold-Mariano:** test that two forecasts have equal expected loss.
- **Holm correction:** controls the chance of any false positive across a family of tests.
- **Point-in-time data:** each date sees only what was actually known then, including pre-revision values.

---

## 6. Do not claim

- That ML "beats the market" or predicts crashes. It doesn't, and the evidence says so.
- That the overlay is statistically better than volatility targeting.
- That the validation is independent.
- That a result is robust if it only held under one label definition.
- Anything about Citizens' internal models or practices.
- That the data source is production-grade. Yahoo is a development source with no redistribution rights.

## 7. Questions to ask them

- How does your model risk team structure effective challenge for market-risk models?
- Which benchmarks does your team insist a new volatility or VaR model beat before it is considered?
- How do you monitor VaR model performance, and what triggers a methodology change?
- Where do you see the most value from machine learning in risk, if ranking versus implied volatility is hard to improve?

## 8. If a live demo fails

Don't debug in the room. Open `docs/generated/validation_report.md` and walk the executive summary, the leakage-control table and the
issues log. The documents are the deliverable; the dashboard is a convenience.
