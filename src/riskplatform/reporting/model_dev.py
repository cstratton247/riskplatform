"""Model Development Document (generated)."""
from __future__ import annotations

import json

import pandas as pd

from .data import ReportData
from .tables import bullets, md_table

MACRO_DESC = {
    "DFF": ("Effective federal funds rate", "daily", "rule lag: one US-federal business day"),
    "DGS10": ("10-year Treasury constant maturity", "daily", "rule lag: one US-federal business day"),
    "DGS2": ("2-year Treasury constant maturity", "daily", "rule lag: one US-federal business day"),
    "T10Y2Y": ("10-year minus 2-year Treasury spread", "daily", "rule lag: one US-federal business day"),
    "UNRATE": ("Unemployment rate", "monthly", "ALFRED vintages (value known on each date)"),
    "CPIAUCSL": ("CPI, all urban consumers, seasonally adjusted", "monthly", "ALFRED vintages (value known on each date)"),
}


def header(rd: ReportData, title: str) -> str:
    m = rd.manifest
    freeze = f"freeze `{m['freeze_id'][:12]}` (commit `{str(m['git_sha'])[:10]}`)" if m else "design not yet frozen"
    return (f"# {title}\n\n*Generated {rd.generated_utc} UTC from the database and code at commit "
            f"`{(rd.git_sha or 'unknown')[:10]}`; {freeze}. Every number below is produced by code from stored "
            f"results.*\n\n")


def dq_summary(rd: ReportData) -> str:
    d = rd.dq
    if d.empty:
        return "_No data-quality results found in the database._\n"
    failed = d[~d["passed"]]
    covered = d["entity"].nunique()
    note = "" if covered >= rd.n_configured_entities else (
        f"\n**Caveat:** the most recent load covered {covered} of {rd.n_configured_entities} configured series.\n")
    summary = (d.groupby("check_name")["passed"].agg(total="count", failed=lambda s: int((~s).sum()))
               .sort_values("failed", ascending=False))
    out = [f"Most recent full load: {len(d):,} checks across {covered} series; {len(failed)} did not pass.\n",
           md_table(summary, 0)]
    if len(failed):
        f = failed[["pipeline", "check_name", "entity", "severity", "details"]].copy()
        f["details"] = f["details"].str.slice(0, 110)
        out += ["\nChecks that did not pass (warnings are retained for review; errors block a load):\n", md_table(f, index=False)]
    return "\n".join(out) + note


def render(rd: ReportData) -> str:
    c, t, v, o, r = rd.cfg, rd.cfg["target"], rd.cfg["validation"], rd.cfg["overlay"], rd.cfg["risk"]
    L = [header(rd, "Model Development Document"), "## 1. Purpose and intended use\n"]
    L.append(bullets([
        ("**Core question:** can public market and economic data forecast periods of elevated S&P 500 volatility, "
        "and does that forecast improve a risk-management decision beyond established benchmarks?"),
        ("**Intended use:** research and demonstration of a point-in-time, leakage-controlled modeling process. "
        "Outputs are decision support, not automated decisions."),
        "**Not intended for:** capital, regulatory, pricing or trading use; multi-asset conclusions (Tier 1 studies one index).",
    ]))
    L.append("## 2. Data\n")
    groups = {k: ", ".join(v) for k, v in c["data"]["tickers"].items()}
    L.append(md_table(pd.DataFrame({"group": list(groups), "tickers": list(groups.values())}), index=False))
    macro = pd.DataFrame([{"series": s, "description": MACRO_DESC.get(s, ("", "", ""))[0],
                           "frequency": MACRO_DESC.get(s, ("", "", ""))[1],
                           "availability": MACRO_DESC.get(s, ("", "", ""))[2]} for s in c["data"]["fred_series"]])
    L.append("\nEconomic series (FRED / ALFRED):\n\n" + md_table(macro, index=False))
    L.append(bullets([
        (f"**Coverage:** prices {rd.price_coverage[0]} to {rd.price_coverage[1]}; modeling sample starts {v['modeling_start']}; "
        f"walk-forward test years {v['test_years'][0]}-{v['test_years'][1]}; final holdout from {v['final_holdout_start']}."),
        ("**Point-in-time policy:** revised monthly series (unemployment, CPI) are read through vintage tables so each date sees only "
        "the value published and current on that date; daily series are available one US-federal business day after observation. "
        "All macro reads go through `macro.latest_known_as_of` or its vectorized mirror, which is tested against a brute-force reference."),
        ("**Vendor:** prices come from Yahoo Finance through an adapter interface (development use only; its terms do not permit "
        "redistribution, so a licensed source must replace it before any public deployment)."),
    ]))
    L.append("### Data-quality controls\n\n" + dq_summary(rd))
    L.append(f"""
## 3. Target definition

For day *t*, forward realized volatility over the next {t['horizon_days']} trading days is
`RV_fwd(t) = sqrt(252/{t['horizon_days']} * sum_(i=1..{t['horizon_days']}) r_(t+i)^2)` on `{t['asset']}` log returns. The label is 1 when
`RV_fwd(t)` exceeds the {t['threshold_quantile']:.0%} quantile of the previous {t['threshold_lookback_obs']} **fully observed** `RV_fwd` values.
A value `RV_fwd(s)` is only known once day *s*+{t['horizon_days']} has closed, so the threshold at *t* uses `s <= t-{t['horizon_days']}`; using
`s <= t` would leak future information. Each label records `label_known_date`, so training queries can exclude labels that were not yet known.
""")
    fd = pd.DataFrame([{"feature": f.name, "group": f.group, "lookback_days": f.lookback_days, "definition": f.formula,
                        "set": "extended" if f.extended else "base"} for f in rd.feature_defs])
    L.append("## 4. Features\n\nAll features use information through the close of day *t* only.\n\n" + md_table(fd, 0, index=False))
    ms = pd.DataFrame([{"model": n, "family": s["family"], "n_features": len(s["features"]),
                        "hyperparameters": json.dumps(s["hyperparameters"], separators=(",", ":"))[:160]}
                       for n, s in rd.specs.items()])
    L.append("""
## 5. Models and statistical methodology

The ladder runs from a no-skill baseline through established volatility benchmarks to machine-learning models, so any
claimed improvement is measured against something hard to beat.

""" + md_table(ms, index=False) + """
**Tuning.** Hyperparameters are chosen only inside each training window with expanding, purged inner cross-validation validating
on each of the last three calendar years; the inner metric is log loss. Every configuration tried is logged to `ml.model_trial`.
Strictly positive volatility inputs are log-transformed; standardization is fit on training data only.

**Primary metric.** Fold-averaged PR-AUC (each test year weighted equally). Secondary: ROC-AUC, Brier score, log loss, ECE. This was
adopted after the first benchmark results showed pooled metrics mix within-year ranking with year-to-year base-rate shifts; the change is logged as a post-hoc decision.

**Inference.** Paired stationary block bootstrap (expected block length """ + str(rd.cfg["stats"]["mean_block_length"]) + """) for fold-averaged PR-AUC differences,
Diebold-Mariano tests on log loss with a Bartlett HAC variance (lag horizon-1) and the Harvey-Leybourne-Newbold correction, and Holm adjustment within each pre-declared family.
""")
    L.append(f"""## 6. Validation design

- **Walk-forward:** expanding window, retrained each January; a training row is eligible only if its label was known before the test year began (this purges the {t['horizon_days']}-day overlap).
- **Final holdout** ({v['final_holdout_start']} onward): removed from the data before any experiment code runs. The design is frozen with a manifest of code hashes, configuration, model definitions and a data fingerprint; the holdout command refuses to run if anything differs, and refuses to run twice.
- **Hypotheses H1-H4** were declared before the tests were run (H4, the GARCH comparison, was added after the first results and is reported as its own family).
""")
    L.append(f"""## 7. Decision-level evaluation

A position decided at the close of day *t* is applied to the return of day *t*+{o['execution_lag_days']}. Exposure rules: buy-and-hold; EWMA volatility targeting
(lambda {o['ewma_lambda']}); VIX targeting; a probability rule `exposure = 1 - p` from the primary model (`{o['primary_model']}`) and the secondary (`{o['secondary_model']}`); and a constant exposure matched to the primary rule's average.
Target volatility {o['target_vol']:.0%}, costs {o['cost_bps_base']} bps per unit of turnover (sensitivity {o['cost_bps_sensitivity']}), no leverage; idle capital earns the fed funds rate known before the day. Evaluated on {o['instrument']}.
""")
    L.append(f"""## 8. Risk engine

Portfolio `{r['portfolio']}` (daily rebalanced). One-day VaR and Expected Shortfall at {r['confidence_levels']} by four methods: historical simulation ({r['window']}-day window),
normal and Student-t ({r['student_t_df']} d.f.) with EWMA volatility, and GJR-GARCH filtered historical simulation (re-estimated each January on prior data only).
Backtests: Kupiec proportion-of-failures, Christoffersen independence and conditional coverage, Basel traffic-light zones over rolling 250-day windows, and an ES ratio.
Stress: historical replays, a beta-scaled equity shock, explicit joint shocks, a stressed covariance (volatility and correlation), and a GJR-GARCH Monte Carlo.
""")
    L.append("""## 9. Implementation

- **Architecture:** compute offline, serve precomputed. Batch jobs write versioned results to PostgreSQL; a read-mostly API serves precomputed rows.
- **Schemas:** `ref`, `raw` (immutable vendor pulls with payload hashes), `mkt`, `macro` (vintages with an exclusion constraint against overlapping validity), `feat`, `ml` (labels, model versions, predictions, evaluations, trials), `ops` (pipeline runs, data-quality results).
- **Integrity:** idempotent upserts, database CHECK constraints (including finite feature values), data-quality gates that fail loudly, one transaction per ticker.
- **Reproducibility:** every model version records its training window, hyperparameters, data hash and git commit; the freeze manifest fixes the final design.
- **Commands:** `load-prices`, `load-macro`, `build-features`, `build-labels`, `walk-forward`, `compare`, `overlay`, `risk`, `freeze`, `holdout`, `report`.
""")
    L.append("""## 10. Assumptions and known limitations

""" + bullets([
        "A single index is studied; conclusions do not transfer to individual assets or other markets without new evidence.",
        "Overlapping five-day labels make observations dependent; block bootstrap and HAC variance address this, but effective sample sizes are smaller than row counts suggest.",
        "The label is defined relative to a trailing threshold, so the share of elevated days varies strongly between years; calibration metrics such as ECE are noisy at about 250 observations per fold.",
        "Vendor price data can be restated; results moved slightly across data pulls, more for tree models on the sparser label (see issue D-08 in the validation report).",
        "Transaction costs are a flat basis-point charge on turnover; market impact, financing and taxes are ignored.",
        "The Monte Carlo and filtered historical simulation assume the fitted GJR-GARCH dynamics are stable between yearly re-estimations.",
        "The final holdout was designed before it was touched, but the design followed the walk-forward results, so it is clean only with respect to choices made after the freeze.",
    ]))
    return "".join(x if x.endswith("\n") else x + "\n" for x in L)
