"""Independent Validation Report (generated), written in the style of SR 11-7 model validation.

The validator here is the model developer playing an adversarial role, so independence is
simulated; the report says so. Every result statement is produced by a rule from stored tables.
"""
from __future__ import annotations

import pandas as pd

from . import holdout_view
from .data import ReportData
from .model_dev import dq_summary, header
from .tables import (
    ALPHA,
    _losses,
    _wins,
    analysis_statements,
    bullets,
    comparison_lines,
    drift_statements,
    md_table,
    scorecard,
)

LEAKAGE = [
    ("L1", "Label threshold uses future data", "Threshold uses only RV_fwd(s) with s <= t-h; label_known_date stored",
     "test_threshold_truncation_invariance, test_naive_threshold_would_fail_the_leakage_test"),
    ("L2", "Overlapping labels straddle train/test", "Training rows require label_known_date < test start (purge)",
     "test_training_labels_are_known_before_the_test_block_and_overlap_is_purged"),
    ("L3/L4", "Macro release timing and revisions", "Vintage tables; reads only via point-in-time lookup",
     "test_pit_monthly_matches_bruteforce_including_revisions, test_pit_daily_matches_bruteforce_and_respects_release_lag; verified on real data (UNRATE April 2020 visible only from 2020-05-08)"),
    ("L5", "Look-ahead inside rolling features", "Backward-only windows",
     "test_truncation_invariance_of_every_feature, test_future_shocks_do_not_change_past_features, test_the_invariance_test_has_teeth"),
    ("L6", "Scaling or fitting on all data", "All preprocessing inside per-fold pipelines fit on training rows",
     "test_test_period_labels_never_leak_into_predictions"),
    ("L7", "Tuning on test folds / reusing the holdout", "Inner purged CV only; holdout removed before experiments; freeze manifest; single-use holdout",
     "test_inner_splits_are_purged_and_chronological, test_final_holdout_cannot_influence_anything, freeze tests"),
    ("L8", "Multiple testing", "Pre-declared hypotheses, trial log, Holm adjustment within families", "see Section 6"),
    ("L9", "Adjusted-price artifacts", "Features use returns and ratios, never price levels", "design review"),
    ("L10", "Vendor restatement", "Raw pulls retained with hashes; revision check; data fingerprint at freeze", "see issue D-08"),
    ("L11", "Calendar misalignment", "NYSE calendar; macro forward-fill only from past values; stale-calendar guard", "test_rows_beyond_a_stale_calendar_block_instead_of_being_dropped"),
    ("L12", "Survivorship bias", "Not applicable at Tier 1 (one index, fixed ETFs); a Tier 2 constraint", "n/a"),
    ("L13", "Optimistic backtest execution", "Two-day execution lag, costs, no leverage",
     "test_exposure_decided_at_close_applies_two_days_later, test_turnover_costs_and_cash"),
]

ISSUES = [
    ("D-01", "Feature load", "Warm-up gaps were stored as NaN (1,789 rows) because pandas 3 `stack()` no longer drops them.",
     "Row count equalled features x days exactly", "Explicit finite filter, unit test, and a database CHECK constraint (migration 003)"),
    ("D-02", "Price load", "`^VIX` carried two rows dated on exchange holidays (values differed from the prior close).",
     "Data-quality check `non_trading_dates`", "Drop-and-flag rule for a tiny off-calendar share; raw pull keeps the rows"),
    ("D-03", "Price refresh", "A stale trading calendar made new, real trading days look like off-calendar filler and be dropped for every ticker.",
     "Warning on every ticker; row counts unchanged after a refresh", "Calendar extends on every load; rows beyond the calendar now block (`calendar_stale`)"),
    ("D-04", "Evaluation", "Pooled metrics mixed within-year ranking with year-to-year base-rate shifts (a no-skill model scored far from 0.5 pooled).",
     "First benchmark results", "Primary metric changed to fold-averaged PR-AUC; recorded as a post-hoc decision"),
    ("D-05", "Evaluation", "GARCH rung (listed in the spec) was implemented after the first results were seen.",
     "Process review", "Reported as its own comparison family"),
    ("D-06", "Testing", "Several of the developer's own test expectations were wrong while the code was right (Kupiec zero-exception case, Christoffersen threshold, single-day de-risk turnover, EWMA initialization).",
     "Failing tests checked against hand calculations", "Tests corrected; no production code changed"),
    ("D-07", "Model", "Own GJR-GARCH implementation (scipy) instead of a library.",
     "Independent check", "Parameter-recovery tests and a cross-check against the `arch` library"),
    ("D-08", "Data vendor", "Across repeated data pulls, fold-mean PR-AUC moved in the third or fourth decimal for most models, and by roughly 0.004 for one tree-based model under the sparser 90th-percentile label. `riskplatform revisions` confirmed that the vendor restates adjusted closes between pulls (16 of 21 tickers; largest relative change 2.5e-6; raw close never; measured on two pulls 2 h 45 min apart). That this restatement is the whole cause was not isolated by experiment; tree models amplify small input changes.",
     "Repeated refresh, then a diff of the two latest stored pulls", "Disclosed as a noise floor that is larger for tree models on sparse labels. The revision check now covers adjusted close (tolerance 1e-4), `riskplatform revisions` diffs pulls, the data is fingerprinted at freeze, and no reload is allowed between freeze and holdout"),
]

MONITORING = [
    "**Data quality:** every load runs the documented checks; any blocking failure stops the load and is visible in `ops.dq_check_result`.",
    "**Input drift:** `riskplatform monitor` on every data refresh and at least weekly: a Kolmogorov-Smirnov distance per feature against the training period (flagged above the 95th percentile of the same statistic over random reference windows) plus a training-range check; review when at least 25% of features flag. Features the monitor cannot see shifting (listed as blind below) are covered by data-quality and staleness checks and manual review.",
    "**Prediction drift:** monitor the mean and spread of predicted probabilities against the training distribution.",
    "**Performance:** rolling 250-day Brier score and PR-AUC against the HAR and VIX benchmarks; investigate if the model falls behind a benchmark it previously beat.",
    "**Calibration:** reliability table refreshed quarterly; recalibrate or retrain if systematic over- or under-prediction persists.",
    "**VaR/ES:** track exceptions weekly; a Basel yellow zone triggers review, red triggers method change.",
    "**Retraining:** annually (each January) with the same purged procedure; any methodology change re-opens this validation.",
]

LIMITS = [
    "Independence is simulated: the developer wrote the models and this report. A production validation would use a separate team.",
    "Results rest on one index and about eleven test years; wide confidence intervals are the honest uncertainty.",
    "Several tests were run (see Section 6); borderline p-values should be read as suggestive.",
    "The 2024+ holdout is short{span}, so its intervals are wide and its tests have limited power; the per-fold counts of elevated days and the expected number of VaR exceptions are in Section 9.",
    "Yahoo Finance is an unofficial source with no redistribution rights; the adapter interface exists so a licensed source can replace it.",
]


def limits(rd: ReportData) -> list[str]:
    """LIMITS with the holdout's length filled in from the frozen record's own dates."""
    d = holdout_view.holdout_dates(rd.holdout_md) if rd.holdout_md else None
    span = ""
    if d:
        years = (pd.Timestamp(d[1]) - pd.Timestamp(d[0])).days / 365.25
        span = f" ({d[0]} to {d[1]}, {years:.1f} years)"
    return [x.replace("{span}", span) for x in LIMITS]


def _prevalence_range(rd) -> tuple[float, float] | None:
    qb = rd.q.get(rd.primary_q)
    return None if qb is None else (float(qb["prevalence"].min()), float(qb["prevalence"].max()))


def _fixed_summary(rd: ReportData) -> str:
    b = rd.fixed["block"]
    parts = []
    for hid, bench in (("H1", "har_logit"), ("H2", "vix_logit")):
        w = _wins(b["tests"], bench)
        parts.append(f"{hid} " + (f"supported: {', '.join(w)}" if w else "not supported"))
    g = _wins(b.get("garch_tests"), "garch_logit")
    parts.append("H4 " + (f"supported: {', '.join(g)}" if g else "not supported"))
    s = f"Robustness, fixed {rd.fixed['level']:.0%} volatility label: " + "; ".join(parts) + "."
    lost = _losses(b["tests"], "vix_logit")
    if lost:
        s += " The VIX-only model ranks significantly better than " + ", ".join(f"`{m}`" for m in lost) + " (Holm-adjusted)."
    return s


def exec_summary(rd: ReportData) -> list[str]:
    items = []
    qb = rd.q.get(rd.primary_q)
    if qb is not None:
        fm = qb["fold_mean"]
        items.append(f"Primary label (quantile {rd.primary_q:.2f}): best fold-averaged PR-AUC is `{fm['pr_auc'].idxmax()}` "
                     f"({fm['pr_auc'].max():.3f}); best log loss `{fm['log_loss'].idxmin()}` ({fm['log_loss'].min():.3f}); "
                     f"best Brier `{fm['brier'].idxmin()}` ({fm['brier'].min():.3f}).")
        sc = scorecard({q: b["tests"] for q, b in rd.q.items()}, {q: b["garch_tests"] for q, b in rd.q.items() if "garch_tests" in b},
                       rd.overlay["tests"] if rd.overlay else None, rd.primary_q, rd.sensitivity_q,
                       rd.cfg["overlay"]["primary_model"])
        for h, row in sc.iterrows():
            items.append(f"{h}: {row.iloc[0]}" + (f" (robustness run: {row.iloc[1]})" if row.iloc[1] not in ("n/a", "not run") else ""))
    if rd.fixed:
        items.append(_fixed_summary(rd))
    if rd.overlay:
        p = rd.overlay["performance"]
        mp = f"model_{rd.cfg['overlay']['primary_model']}"
        base = p.drop(index=[i for i in p.index if i.startswith("model_")])
        best = base["sharpe"].idxmax()
        items.append(f"Overlay (net of costs): `{mp}` net Sharpe {p.loc[mp, 'sharpe']:.3f} vs best baseline `{best}` {base.loc[best, 'sharpe']:.3f}; "
                     f"max drawdown {p.loc[mp, 'max_drawdown']:.1%} vs {p.loc['buy_hold', 'max_drawdown']:.1%} for buy-and-hold.")
    if rd.risk:
        t = rd.risk["table"]
        t99 = t[t["conf"] == 0.99]
        ok = list(t99[t99["kupiec_p"] >= ALPHA]["method"])
        items.append("At 99% VaR, methods not rejected by the Kupiec test: " + (", ".join(f"`{m}`" for m in ok) if ok else "none") + ".")
    d = rd.dq
    items.append(f"Data quality: {int((~d['passed']).sum())} of {len(d)} checks in the latest load did not pass; none blocked the load." if not d.empty
                 and not ((~d["passed"]) & (d["severity"] == "error")).any() else
                 "Data quality: at least one blocking check failed in the latest load; see Section 4.")
    items.append("Final holdout: " + ("evaluated once; results in Section 9." if rd.holdout_md else "not yet evaluated."))
    items += holdout_view.exec_items(rd)
    return items


def findings(rd: ReportData) -> pd.DataFrame:
    rows = []
    n = [0]

    def add(sev, finding, rec):
        n[0] += 1
        rows.append({"id": f"F-{n[0]:02d}", "severity": sev, "finding": finding, "recommendation": rec})

    qb = rd.q.get(rd.primary_q)
    if qb is not None:
        lo, hi = _prevalence_range(rd)
        add("Medium", f"The share of elevated-volatility days ranges from {lo:.1%} to {hi:.1%} across test years because the label is relative to a trailing threshold; pooled metrics and calibration scores are therefore unstable.",
            "Report fold-averaged metrics (done); consider threshold-relative features or a longer threshold window as future work, confirmed on untouched data.")
        sc = scorecard({q: b["tests"] for q, b in rd.q.items()}, {q: b["garch_tests"] for q, b in rd.q.items() if "garch_tests" in b},
                       rd.overlay["tests"] if rd.overlay else None, rd.primary_q, rd.sensitivity_q, rd.cfg["overlay"]["primary_model"])
        h2 = sc.loc[next(i for i in sc.index if i.startswith("H2"))].iloc[0]
        if h2.startswith("Not"):
            add("Medium", "No machine-learning model is significantly better than a one-feature VIX model at ranking elevated-volatility days.",
                "Present the ML contribution as calibration and breadth, not ranking superiority; keep the VIX benchmark in all comparisons.")
        h1 = sc.loc[next(i for i in sc.index if i.startswith("H1"))]
        if h1.iloc[0].startswith("Supported") and rd.sensitivity_q and h1.iloc[1].startswith("Not"):
            add("Medium", f"The H1 result (ML beats HAR) holds under the primary label but not under the quantile-{rd.sensitivity_q:.2f} robustness label.",
                "Describe H1 as supported only under the primary definition.")
        if rd.fixed:
            for hid, bench, what in (("H1", "har_logit", "HAR"), ("H2", "vix_logit", "the VIX-only model")):
                main, fx = _wins(qb["tests"], bench), _wins(rd.fixed["block"]["tests"], bench)
                if main and not fx:
                    add("Medium", f"The {hid} result (ML beats {what}) holds under the primary label but not under the fixed {rd.fixed['level']:.0%} volatility label.",
                        f"Describe {hid} as supported only for the adaptive, regime-relative definition of elevated volatility.")
                elif fx and not main:
                    add("Low", f"ML beats {what} under the fixed {rd.fixed['level']:.0%} volatility label but not under the primary label.",
                        "Report this as a definition-dependent result, not a general one.")
        runs = [("primary label", qb["tests"])]
        runs += [(f"quantile-{q:.2f} label", b["tests"]) for q, b in sorted(rd.q.items()) if q != rd.primary_q]
        if rd.fixed:
            runs.append((f"fixed {rd.fixed['level']:.0%} volatility label", rd.fixed["block"]["tests"]))
        for desc, tests_df in runs:
            for bench, what in (("vix_logit", "the VIX-only model"), ("har_logit", "the HAR-logit benchmark")):
                lost = _losses(tests_df, bench)
                if lost:
                    add("Medium", f"Under the {desc}, {what} ranks elevated-volatility days significantly better than "
                        + ", ".join(f"`{m}`" for m in lost) + " (PR-AUC, Holm-adjusted).",
                        "Do not describe these models as improving on the benchmark's ranking; report the result as dependent on the label definition.")
        fm = qb["fold_mean"]
        others = fm.drop(index="prevalence")["ece"] if "prevalence" in fm.index else fm["ece"]
        if "prevalence" in fm.index and others.min() <= fm.loc["prevalence", "ece"] <= others.max():
            add("Low", f"ECE of the no-skill model ({fm.loc['prevalence', 'ece']:.3f}) lies within the range of the real models ({others.min():.3f} to {others.max():.3f}); ECE is not discriminating at this sample size.",
                "Rely on Brier score and log loss for probability quality; keep reliability tables as diagnostics only.")
    if rd.overlay is not None:
        t = rd.overlay["tests"]
        prim = t[t["model_rule"] == f"model_{rd.cfg['overlay']['primary_model']}"]
        if not prim.empty and (prim["p_holm"] >= ALPHA).all():
            add("Medium", "The model-driven overlay's Sharpe advantage over every baseline is statistically indistinguishable from zero (Holm-adjusted).",
                "Do not claim the model improves the decision; report the drawdown reduction and its sensitivity to execution lag and costs as descriptive findings.")
        sens = rd.overlay["sensitivity"]
        lag, cost = rd.cfg["overlay"]["execution_lag_days"], rd.cfg["overlay"]["cost_bps_base"]
        s = sens[(sens["lag"] == lag) & (sens["cost_bps"] == cost)]
        mp = f"model_{rd.cfg['overlay']['primary_model']}"
        if not s.empty and s["ewma_vol_target"].max() >= s[mp].iloc[0] - 0.05:
            add("Medium", f"At the base lag and cost, the EWMA baseline's best target-volatility setting (Sharpe {s['ewma_vol_target'].max():.3f}) is within 0.05 of the model rule ({s[mp].iloc[0]:.3f}).",
                "Present baseline comparisons across target volatilities, not at a single setting.")
    if rd.risk is not None:
        t99 = rd.risk["table"][rd.risk["table"]["conf"] == 0.99]
        bad = list(t99[t99["kupiec_p"] < ALPHA]["method"])
        good = t99[t99["kupiec_p"] >= ALPHA]
        if bad:
            add("High", "At 99% VaR these methods are rejected by the Kupiec test: " + ", ".join(f"`{m}`" for m in bad) + ".",
                "Do not use the rejected methods for 99% limits without a multiplier or recalibration.")
        for r in good.itertuples():
            if r.indep_p < ALPHA:
                add("Low", f"`{r.method}` passes Kupiec at 99% but its exceptions cluster (independence p = {r.indep_p:.3f}).",
                    "Monitor exception clustering; consider a shorter re-estimation interval.")
        if "es_test_p_holm" in t99:
            for r in t99[t99["es_test_p_holm"] < ALPHA].itertuples():
                direction = "understates" if r.es_mean_dev > 0 else "overstates"
                add("High" if r.es_mean_dev > 0 else "Low",
                    f"`{r.method}` {direction} expected shortfall at 99%: on exception days realized loss averages {r.es_mean_dev:+.1%} versus its predicted ES (bootstrap p = {r.es_test_p:.3f}, Holm-adjusted across all methods and levels {r.es_test_p_holm:.3f}).",
                    "Do not use this method's ES for capital or limits without a scaling factor." if r.es_mean_dev > 0
                    else "ES is conservative; acceptable for limits but check that it is not inflating capital needs.")
        j = rd.risk["joint"]
        if j and "stock_bond_selloff" in j:
            add("Medium", f"The portfolio's loss in a 20% equity shock ranges from {min(v[1] for v in j.values()):.1%} to {max(v[1] for v in j.values()):.1%} depending only on bond behavior, versus {rd.risk['beta_shock']:.1%} under the beta-scaled scenario.",
                "Report joint-shock scenarios alongside historical replays; do not rely on average betas for diversification claims.")
    if rd.trials is not None and not rd.trials.empty:
        tests = sum(len(b["tests"]) + len(b.get("garch_tests", [])) for b in rd.q.values()) + (len(rd.overlay["tests"]) if rd.overlay else 0)
        if rd.fixed:
            tests += len(rd.fixed["block"]["tests"]) + len(rd.fixed["block"].get("garch_tests", []))
        add("Low", f"{int(rd.trials['configs'].sum())} hyperparameter configurations ({int(rd.trials['fits'].sum())} inner-CV fits) and {tests} formal comparisons were run.",
            "Treat borderline p-values as suggestive; the holdout is the confirmatory test.")
    if rd.analysis:
        st = analysis_statements(rd.analysis)
        over = [ln.split("`")[1] for ln in st["calibration"] if "overconfident" in ln]
        if over:
            add("Medium", "These models are overconfident (calibration slope interval entirely below 1): " + ", ".join(f"`{m}`" for m in over) + ".",
                "Do not publish their probabilities as probabilities without recalibration fitted inside training windows; rank-based use is unaffected.")
        calm = [ln for ln in st["regime"] if ln.startswith("calm days") and "excludes 0.5 from above for no model" in ln]
        if calm:
            add("Medium", "Within calm-market days no model shows demonstrated ranking skill (every ROC-AUC interval includes 0.5 or lies below it); pooled skill may largely come from separating calm from stressed periods.",
                "Describe the signal as a regime-level risk indicator; do not claim day-to-day discrimination in calm markets.")
    if rd.drift:
        dl = pd.DataFrame(rd.drift["latest"])
        blind = dl[~dl["detects_shift"]]["feature"].tolist()
        if blind:
            add("Low", "The drift monitor cannot reliably detect a shift in: " + ", ".join(f"`{f}`" for f in blind) + ".",
                "Cover these through data-quality and staleness checks and manual review; do not read their silence as stability.")
        if rd.drift["status"] == "review":
            add("Medium", f"The input-drift monitor is at `review`: {rd.drift['share_flagged']:.0%} of features are outside their usual range or distribution.",
                "Treat current forecasts with extra caution until the drivers of the shift are understood.")
        if rd.drift.get("data_stale"):
            add("Medium", f"The drift check ran on data that was {rd.drift['data_age_bdays']} business days old.",
                "Refresh prices and macro data, rebuild features, and rerun `riskplatform monitor`.")
    for sev, finding, rec in holdout_view.finding_rows(rd):
        add(sev, finding, rec)
    add("Low", "Price data come from an unofficial vendor with no redistribution rights.", "Replace the Yahoo adapter with a licensed source before any public deployment.")
    return pd.DataFrame(rows)


def _drift_section(d: dict) -> str:
    h = pd.DataFrame(d["fold_history"])[["fold", "n_days", "n_shifted", "n_out_of_range", "n_flagged", "share_flagged", "share_blind"]]
    lt = pd.DataFrame(d["latest"]).sort_values("ks", ascending=False).head(8)[
        ["feature", "ks", "ks_null_p95", "share_outside_range", "mean_shift_sd", "power_up", "power_down", "flagged"]]
    return ("\n**Input-drift monitoring**\n\n" + bullets(drift_statements(d))
            + "\nMost-shifted features in the latest window:\n\n" + md_table(lt, index=False)
            + "\nHow often the monitor fires on development years (each test year against its own training window):\n\n"
            + md_table(h, 2, index=False) + "\n**How to read this**\n\n" + bullets(d["notes"]))


def _analysis_section(a: dict) -> str:
    st = analysis_statements(a)
    gi = pd.DataFrame(a["group_importance"])[["model", "group", "n_features", "mean_delta", "delta_per_feature", "folds_positive", "n_folds"]]
    cal = pd.DataFrame(a["calibration"])[["model", "slope", "slope_lo", "slope_hi", "intercept", "intercept_lo", "intercept_hi"]]
    rg = pd.DataFrame(a["regime_performance"])
    cols = [c for c in ("model", "regime", "n", "prevalence", "mean_forecast", "roc_auc", "roc_auc_lo", "roc_auc_hi", "log_loss") if c in rg]
    r = a["meta"]["regimes"]
    return ("### Drivers, calibration and regime stability (RQ3)\n\n"
            f"All figures are out of sample over the walk-forward folds. Regimes by VIX on the forecast date: calm below {r['calm_max']:.0f}, "
            f"stressed at or above {r['stressed_min']:.0f}, normal between; they only group days and are never a model input.\n\n"
            "**What the models rely on** (rise in log loss when a feature group is shuffled; magnitudes are comparable within a model, not across models):\n\n"
            + bullets(st["drivers"]) + "\nGroup importance:\n\n" + md_table(gi, 4, index=False)
            + "\n**Calibration** (slope 1 and intercept 0 are perfect):\n\n" + bullets(st["calibration"]) + "\n" + md_table(cal, index=False)
            + "\n**Performance by volatility regime** (ROC-AUC with 95% block-bootstrap interval; PR-AUC is omitted because base rates differ by regime):\n\n"
            + bullets(st["regime"]) + "\n" + md_table(rg[cols], index=False)
            + "\n**Caveats**\n\n" + bullets(a["disclosures"]))


def _demote(md: str) -> str:
    """Push headings down one level; drop the document's own title, which Section 9's heading replaces."""
    lines = md.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(("#" + ln if ln.startswith("#") else ln) for ln in lines).lstrip("\n")


def _holdout_section(rd: ReportData) -> str:
    st = holdout_view.statements(rd)
    head = ("**Outcome (rule-generated from the tables below, which were recomputed from the saved holdout predictions and match the frozen record):**\n\n"
            + bullets(st) + "\n") if st else (f"_{rd.holdout_note}_\n\n" if rd.holdout_note else "")
    return head + _demote(rd.holdout_md)


def render(rd: ReportData) -> str:
    c, o = rd.cfg, rd.cfg["overlay"]
    qb = rd.q.get(rd.primary_q)
    L = [header(rd, "Independent Validation Report"), "## 1. Executive summary\n", bullets(exec_summary(rd))]
    L.append("""## 2. Scope, independence and approach

""" + bullets(LIMITS[:1]) + """
The validation followed an outcomes-first approach: (1) review conceptual soundness and leakage controls, (2) review data and implementation,
(3) analyse out-of-sample outcomes and sensitivity, (4) disclose multiple testing, (5) record limitations, findings and a monitoring plan.
**Suggested model tier:** low materiality (research and demonstration); the validation depth reflects the project goal, not production risk appetite.
""")
    L.append("## 3. Conceptual soundness and leakage controls\n\nA forecast is only meaningful if it uses information available at the time. Each risk below has a control and, where possible, an automated test.\n\n"
             + md_table(pd.DataFrame(LEAKAGE, columns=["id", "risk", "control", "enforced by"]), index=False))
    L.append("## 4. Data and implementation review\n\n### Data-quality results\n\n" + dq_summary(rd))
    L.append("\n### Issues found and resolved during development\n\n" + md_table(
        pd.DataFrame(ISSUES, columns=["id", "area", "issue", "how found", "resolution"]), index=False))
    L.append("## 5. Outcomes analysis\n")
    if qb is None:
        L.append("_No walk-forward predictions found in the database._\n")
    else:
        L.append(f"### Fold-averaged metrics, primary label (quantile {rd.primary_q:.2f})\n\n" + md_table(qb["fold_mean"]))
        L.append("PR-AUC by test year:\n\n" + md_table(qb["per_fold_pr_auc"]))
        L.append("\nShare of elevated days per test year (no-skill model's prevalence):\n\n"
                 + md_table(qb["prevalence"].rename("prevalence").to_frame()))
        L.append("### Pre-declared comparisons (ML vs HAR / VIX)\n\n" + bullets(comparison_lines(qb["tests"])))
        if "garch_tests" in qb:
            L.append("### ML vs GARCH (own family; added after first results)\n\n" + bullets(comparison_lines(qb["garch_tests"])))
        if rd.sensitivity_q:
            sb = rd.q[rd.sensitivity_q]
            L.append(f"### Robustness: label quantile {rd.sensitivity_q:.2f}\n\n" + md_table(sb["fold_mean"])
                     + "\n" + bullets(comparison_lines(sb["tests"])))
        if rd.fixed:
            fb = rd.fixed["block"]
            none = [str(i) for i, v in fb["prevalence"].items() if v == 0]
            L.append(f"### Robustness: fixed volatility threshold ({rd.fixed['level']:.0%} annualized)\n\n"
                     "Elevated means the next 5 days' realized volatility exceeds a fixed level, declared before any results. "
                     "Unlike the primary label this does not adapt to the volatility regime, so the share of elevated days swings by year; "
                     + (f"years with no elevated days ({', '.join(none)}) have undefined PR-AUC and drop out of the fold averages.\n\n"
                        if none else "every test year had at least one elevated day.\n\n")
                     + md_table(fb["fold_mean"]) + "\nShare of elevated days per test year:\n\n"
                     + md_table(fb["prevalence"].rename("prevalence").to_frame()) + "\n" + bullets(comparison_lines(fb["tests"])))
        sc = scorecard({q: b["tests"] for q, b in rd.q.items()}, {q: b["garch_tests"] for q, b in rd.q.items() if "garch_tests" in b},
                       rd.overlay["tests"] if rd.overlay else None, rd.primary_q, rd.sensitivity_q, o["primary_model"])
        L.append("### Hypothesis scorecard\n\n" + md_table(sc))
    if rd.analysis:
        L.append(_analysis_section(rd.analysis))
    else:
        L.append("### Drivers, calibration and regime stability (RQ3)\n\n_Not generated: run `riskplatform analyze`, then regenerate this report._\n")
    if rd.overlay:
        L.append(f"### Decision-level overlay ({rd.overlay['window'][0]} to {rd.overlay['window'][1]}; {o['cost_bps_base']} bps, {o['execution_lag_days']}-day lag)\n\n"
                 + md_table(rd.overlay["performance"]) + "\nEpisodes (total return and max drawdown within the window):\n\n"
                 + md_table(rd.overlay["episodes"]) + "\nSharpe differences (95% block bootstrap, Holm within family):\n\n"
                 + md_table(rd.overlay["tests"], index=False) + "\nNet Sharpe across lag, cost and target-volatility settings:\n\n"
                 + md_table(rd.overlay["sensitivity"], index=False))
    if rd.risk:
        r = rd.risk
        t = r["table"]
        L.append(f"### Risk engine ({r['port_first']} to {r['port_last']}, portfolio {c['risk']['portfolio']})\n\n"
                 + md_table(t.drop(columns=["basel_green", "basel_yellow", "basel_red"]), index=False)
                 + "\nBasel traffic light, 99% VaR (share of rolling 250-day windows):\n\n"
                 + md_table(t[t["conf"] == 0.99][["method", "basel_green", "basel_yellow", "basel_red"]], index=False)
                 + "\nPortfolio metrics:\n\n" + md_table(r["metrics"].rename("value").to_frame()) + "\nHistorical replays:\n\n"
                 + md_table(r["replays"]))
        betas = str({k: round(v, 2) for k, v in r["betas"].items()})
        sh = [f"Beta-scaled equity shock ({c['risk']['stress']['equity_shock']:.0%}): portfolio {r['beta_shock']:.2%} (betas {betas})"]
        sh += [f"Joint shock `{n}` {s}: portfolio {loss:.2%}" for n, (s, loss) in r["joint"].items()]
        sh.append(f"Gaussian 1-day 99%: baseline VaR {r['stress']['baseline']['var']:.2%} / ES {r['stress']['baseline']['es']:.2%}; "
                  f"stressed VaR {r['stress']['stressed']['var']:.2%} / ES {r['stress']['stressed']['es']:.2%}")
        sh.append(f"GJR-GARCH Monte Carlo ({r['mc']['paths']:,} paths, {r['mc']['horizon']}-day) from {r['mc']['as_of']}: VaR99 {r['mc']['var']:.2%}, ES99 {r['mc']['es']:.2%} ({r['mc']['seconds']:.2f} s)")
        L.append("\nStress scenarios:\n\n" + bullets(sh))
    L.append("## 6. Multiple testing disclosure\n\n"
             + (md_table(rd.trials, 0, index=False) if rd.trials is not None and not rd.trials.empty else "_No trial log found._\n")
             + "\nHyperparameter configurations were tuned only inside training windows. Formal comparisons were Holm-adjusted within pre-declared families; "
               "the GARCH family and the quantile robustness run were added after first results were seen and are labeled as such.\n")
    L.append("## 7. Findings and recommendations\n\n" + md_table(findings(rd), index=False))
    L.append("## 8. Limitations and ongoing monitoring\n\n**Limitations**\n\n" + bullets(limits(rd)) + "\n**Monitoring plan**\n\n" + bullets(MONITORING)
             + (_drift_section(rd.drift) if rd.drift else "\n**Input-drift monitoring**\n\n_Not generated: run `riskplatform monitor`, then regenerate this report._\n"))
    L.append("## 9. Final holdout results\n\n" + (_holdout_section(rd) if rd.holdout_md else
             "_The holdout has not been evaluated. After `riskplatform holdout` runs once, regenerate this report to include its results._\n"))
    L.append("## 10. Conclusion\n\nThe process controls (point-in-time data, purged walk-forward validation, a frozen single-use holdout, "
             "and multiple-testing discipline) are sound for the stated research purpose. The substantive results above, including their "
             "negative and fragile elements, define what may be claimed. The model is not approved for production decision-making.\n")
    return "".join(x if x.endswith("\n") else x + "\n" for x in L)
