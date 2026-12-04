import copy

import numpy as np
import pandas as pd

from riskplatform.features.compute import FEATURE_DEFS
from riskplatform.models.learners import full_ladder
from riskplatform.reporting import model_dev, validation_report
from riskplatform.reporting.data import ReportData
from riskplatform.reporting.tables import (
    comparison_lines,
    fmt,
    md_table,
    pr_verdict,
    scorecard,
)
from riskplatform.validation.freeze import spec_summary

CFG = {
    "data": {"start_date": "2004-01-01", "tickers": {"indices": ["^GSPC", "^VIX"], "etfs": ["SPY"]},
             "fred_series": ["DFF", "UNRATE"]},
    "target": {"asset": "^GSPC", "horizon_days": 5, "threshold_quantile": 0.8, "threshold_lookback_obs": 252},
    "validation": {"modeling_start": "2006-01-01", "test_years": [2013, 2023], "final_holdout_start": "2024-01-01"},
    "stats": {"bootstrap_draws": 100, "mean_block_length": 20, "dm_horizon": 5, "seed": 1},
    "overlay": {"primary_model": "random_forest", "secondary_model": "logit_tuned", "instrument": "SPY", "target_vol": 0.10,
                "ewma_lambda": 0.94, "execution_lag_days": 2, "cost_bps_base": 5, "cost_bps_sensitivity": [0, 5],
                "max_weight": 1.0},
    "risk": {"portfolio": {"SPY": 0.6, "IEF": 0.4}, "confidence_levels": [0.95, 0.99], "window": 500,
             "ewma_lambda": 0.94, "student_t_df": 5, "stress": {"equity_shock": -0.2}},
}


def _test_row(model, vs, diff, lo, hi, p_holm, ll=-0.01, p_dm=0.5):
    return {"model": model, "vs": vs, "pr_auc_diff": diff, "ci_low": lo, "ci_high": hi, "p_boot": p_holm,
            "logloss_diff": ll, "p_dm": p_dm, "p_boot_holm": p_holm, "p_dm_holm": p_dm}


def _block(h1_win=True, h2_win=False, with_garch=True):
    fm = pd.DataFrame(
        {"pr_auc": [0.50, 0.45, 0.38, 0.21], "roc_auc": [0.76, 0.75, 0.69, 0.5], "brier": [0.147, 0.137, 0.140, 0.167],
         "log_loss": [0.49, 0.436, 0.457, 0.517], "ece": [0.16, 0.12, 0.12, 0.13], "folds_beat_har": [9, 8, 0, 1]},
        index=["logit_tuned", "random_forest", "har_logit", "prevalence"])
    tests = pd.DataFrame([
        _test_row("logit_tuned", "har_logit", 0.1, 0.05, 0.16, 0.006 if h1_win else 0.4),
        _test_row("random_forest", "har_logit", 0.06, 0.02, 0.12, 0.02 if h1_win else 0.4),
        _test_row("random_forest", "vix_logit", -0.02, -0.07, 0.02 if not h2_win else 0.1, 0.5, ll=-0.03, p_dm=0.005),
    ])
    if h2_win:
        tests.loc[2, ["pr_auc_diff", "ci_low", "ci_high", "p_boot_holm"]] = [0.08, 0.02, 0.14, 0.01]
    block = {"fold_mean": fm, "tests": tests,
             "per_fold_pr_auc": pd.DataFrame({"har_logit": [0.1, 0.4], "random_forest": [0.2, 0.5]}, index=["wf_2013", "wf_2014"]),
             "prevalence": pd.Series([0.08, 0.45], index=["wf_2013", "wf_2014"])}
    if with_garch:
        block["garch_tests"] = pd.DataFrame([_test_row("random_forest", "garch_logit", 0.03, -0.01, 0.07, 0.3)])
    return block


def _rd(overlay_p=0.76, kupiec=(0.0, 0.28), holdout=None, q90=True, h1_90=False):
    risk_tab = pd.DataFrame([
        {"method": "historical", "conf": 0.99, "n": 4278, "expected": 42.8, "exceptions": 80, "rate": 0.0187, "kupiec_p": kupiec[0],
         "indep_p": 0.0, "cc_p": 0.0, "es_ratio": 1.04, "avg_var": 0.019, "basel_green": 0.6, "basel_yellow": 0.24, "basel_red": 0.16},
        {"method": "fhs_gjr_garch", "conf": 0.99, "n": 4278, "expected": 42.8, "exceptions": 50, "rate": 0.0117, "kupiec_p": kupiec[1],
         "indep_p": 0.02, "cc_p": 0.04, "es_ratio": 0.99, "avg_var": 0.016, "basel_green": 0.82, "basel_yellow": 0.18, "basel_red": 0.0},
    ])
    perf = pd.DataFrame(
        {"ann_return": [0.134, 0.087, 0.101], "ann_vol": [0.17, 0.10, 0.105], "sharpe": [0.757, 0.768, 0.857],
         "max_drawdown": [-0.337, -0.132, -0.171], "calmar": [0.4, 0.66, 0.59], "cvar95_daily": [-0.026, -0.016, -0.016],
         "avg_exposure": [1.0, 0.76, 0.78], "turnover_per_year": [0.09, 3.9, 9.0]},
        index=["buy_hold", "ewma_vol_target", "model_random_forest"])
    ov_tests = pd.DataFrame([{"model_rule": "model_random_forest", "vs": v, "sharpe_diff": 0.09, "ci_low": -0.06,
                              "ci_high": 0.25, "p_boot": 0.25, "p_holm": overlay_p}
                             for v in ("buy_hold", "ewma_vol_target", "vix_target")])
    sens = pd.DataFrame({"lag": [2], "cost_bps": [5], "target_vol": [0.10], "buy_hold": [0.757], "ewma_vol_target": [0.768],
                         "model_random_forest": [0.857]})
    eps = pd.DataFrame({("total_return", "covid"): [-0.13, -0.04], ("max_drawdown", "covid"): [-0.33, -0.12]},
                       index=["buy_hold", "model_random_forest"])
    dq = pd.DataFrame([
        {"pipeline": "load_prices", "check_name": "duplicate_dates", "severity": "info", "passed": True, "entity": "SPY", "details": "{}"},
        {"pipeline": "load_prices", "check_name": "stale_prices", "severity": "warn", "passed": False, "entity": "SHY",
         "details": '{"max_identical_closes": 5}'},
        {"pipeline": "load_macro", "check_name": "staleness", "severity": "info", "passed": True, "entity": "DFF", "details": "{}"},
    ])
    rd = ReportData(
        cfg=copy.deepcopy(CFG), generated_utc="2026-10-10T00:00:00", git_sha="abcdef1234567", manifest=None,
        holdout_md=holdout, dq=dq, n_configured_entities=3, price_coverage=("2004-01-02", "2026-10-09"),
        trials=pd.DataFrame({"model": ["hist_gb", "random_forest"], "fits": [44, 44], "configs": [4, 4]}),
        feature_defs=FEATURE_DEFS, specs=spec_summary(full_ladder(pd.Series(dtype=float))),
    )
    rd.q[0.8] = _block()
    if q90:
        rd.q[0.9] = _block(h1_win=h1_90)
    rd.overlay = {"performance": perf, "tests": ov_tests, "sensitivity": sens, "episodes": eps,
                  "window": ("2013-01-04", "2023-12-29")}
    rd.risk = {"table": risk_tab, "metrics": pd.Series({"ann_vol": 0.109, "sharpe": 0.6}),
               "replays": pd.DataFrame({"portfolio_return": [-0.24]}, index=["gfc_2008"]),
               "joint": {"stock_bond_selloff": ({"SPY": -0.2, "IEF": -0.1}, -0.16),
                         "flight_to_quality": ({"SPY": -0.2, "IEF": 0.05}, -0.10)},
               "beta_shock": -0.111, "betas": {"SPY": 1.0, "IEF": -0.11},
               "stress": {"baseline": {"var": 0.0159, "es": 0.0182}, "stressed": {"var": 0.0369, "es": 0.0423}},
               "mc": {"var": 0.0387, "es": 0.0487, "seconds": 0.03, "paths": 100000, "horizon": 10, "as_of": "2023-12-29"},
               "port_first": "2005-01-04", "port_last": "2023-12-29"}
    return rd


# ------------------------------------------------------------------ rules
def test_verdict_categories():
    base = {"ci_low": 0.02, "ci_high": 0.1, "p_boot_holm": 0.01}
    assert pr_verdict(base).startswith("supported")
    assert "not significant after Holm" in pr_verdict({**base, "p_boot_holm": 0.2})
    assert "not distinguishable" in pr_verdict({"ci_low": -0.05, "ci_high": 0.05, "p_boot_holm": 0.9})
    assert "favors the benchmark" in pr_verdict({"ci_low": -0.1, "ci_high": -0.02, "p_boot_holm": 0.01})
    lines = comparison_lines(_block()["tests"])
    assert len(lines) == 3 and "Holm p = 0.006" in lines[0]


def test_scorecard_reads_both_runs_and_the_overlay_rule():
    tests = {0.8: _block(h1_win=True)["tests"], 0.9: _block(h1_win=False)["tests"]}
    garch = {0.8: _block()["garch_tests"], 0.9: _block()["garch_tests"]}
    ov = pd.DataFrame([{"model_rule": "model_random_forest", "vs": "ewma_vol_target", "sharpe_diff": 0.09,
                        "ci_low": -0.06, "ci_high": 0.25, "p_boot": 0.25, "p_holm": 0.76}])
    sc = scorecard(tests, garch, ov, 0.8, 0.9)
    h1, h2, h4, h3 = (sc.loc[next(i for i in sc.index if i.startswith(h))] for h in ("H1", "H2", "H4", "H3"))
    assert h1.iloc[0].startswith("Supported") and h1.iloc[1] == "Not supported"
    assert h2.iloc[0] == "Not supported" and h4.iloc[0] == "Not supported"
    assert h3.iloc[0].startswith("Not supported")
    ov.loc[0, ["p_holm"]] = 0.01
    assert scorecard(tests, garch, ov, 0.8, 0.9).loc[next(i for i in sc.index if i.startswith("H3"))].iloc[0].startswith("Supported")
    assert "robustness" in scorecard({0.8: tests[0.8]}, {}, None, 0.8, None).columns[-1]      # no second run: no crash


def test_md_table_formatting():
    t = md_table(pd.DataFrame({"a": [1.23456, np.nan], "b": ["x", "y"]}, index=["r1", "r2"]))
    assert t.splitlines()[0] == "| index | a | b |" and "n/a" in t and "1.235" in t
    assert fmt(1234) == "1,234"


# ------------------------------------------------------------------ documents
def test_both_documents_render_with_every_section_and_no_raw_nans():
    rd = _rd()
    dev = model_dev.render(rd)
    for h in ("## 1. Purpose", "## 2. Data", "## 3. Target", "## 4. Features", "## 5. Models", "## 6. Validation",
              "## 7. Decision-level", "## 8. Risk engine", "## 9. Implementation", "## 10. Assumptions"):
        assert h in dev
    assert "ret_1d" in dev and "garch_logit" in dev and "random_forest" in dev
    assert "5 trading days" in dev and "80% quantile" in dev
    rep = validation_report.render(rd)
    for h in ("## 1. Executive summary", "## 3. Conceptual soundness", "## 5. Outcomes", "## 6. Multiple testing",
              "## 7. Findings", "## 8. Limitations", "## 9. Final holdout", "## 10. Conclusion"):
        assert rep.index(h) >= 0
    assert "not yet evaluated" in rep
    import re
    for doc in (dev, rep):
        assert not re.search(r"\|\s*nan\s*\|", doc, re.IGNORECASE)            # a NaN in a table cell would show as raw "nan"
    assert "L5" in rep and "D-03" in rep


def test_findings_fire_only_when_the_data_say_so():
    rd = _rd(overlay_p=0.76, kupiec=(0.0, 0.28))
    f = validation_report.findings(rd)
    text = " ".join(f["finding"])
    assert "indistinguishable from zero" in text                            # overlay not significant
    assert "rejected by the Kupiec test: `historical`" in text and (f["severity"] == "High").any()
    assert "holds under the primary label but not" in text                  # H1 fragile at 0.9
    assert "VIX model" in text                                              # H2 not supported
    rd2 = _rd(overlay_p=0.01, kupiec=(0.3, 0.28), h1_90=True)
    t2 = " ".join(validation_report.findings(rd2)["finding"])
    assert "indistinguishable from zero" not in t2 and "rejected by the Kupiec" not in t2
    assert "holds under the primary label but not" not in t2


def test_holdout_section_embeds_results_with_demoted_headings():
    rd = _rd(holdout="# Final holdout results\n\n## Pre-declared hypotheses\n\ntext\n")
    rep = validation_report.render(rd)
    assert "### Pre-declared hypotheses" in rep and "not yet evaluated" not in rep
    assert "## 9. Final holdout results" in rep and "## Final holdout results" not in rep   # no duplicate heading
    assert "evaluated once" in "\n".join(validation_report.exec_summary(rd))


def test_report_survives_missing_pieces():
    rd = _rd(q90=False)
    rd.overlay, rd.risk, rd.trials = None, None, None
    assert validation_report.render(rd) and model_dev.render(rd)
    rd.q = {}
    assert "No walk-forward predictions" in validation_report.render(rd)


# ------------------------------------------------------------------ RQ3 section (numbers from a real `analyze` run)
def _rq3_payload():
    cal = [("har_logit", .889, -.060, .598, 1.184, -.584, .359), ("hist_gb", .577, -.527, .401, .730, -.983, -.153),
           ("logit_full", .501, -.713, .347, .655, -1.104, -.360), ("logit_tuned", .506, -.676, .346, .678, -1.089, -.341),
           ("random_forest", .986, -.067, .737, 1.273, -.541, .337), ("vix_logit", 1.238, .423, .868, 1.787, -.295, 1.253)]
    calibration = [{"model": m, "slope": s, "intercept": i, "slope_lo": sl, "slope_hi": sh, "intercept_lo": il, "intercept_hi": ih, "n": 2768}
                   for m, s, i, sl, sh, il, ih in cal]
    reg = [("har_logit", "calm", 1244, .088, .118, .480, .390, .572), ("har_logit", "normal", 1169, .247, .226, .684, .602, .747),
           ("har_logit", "stressed", 355, .504, .384, .744, .612, .838), ("hist_gb", "calm", 1244, .088, .110, .545, .462, .621),
           ("hist_gb", "normal", 1169, .247, .253, .637, .540, .718), ("hist_gb", "stressed", 355, .504, .488, .742, .611, .834),
           ("logit_full", "calm", 1244, .088, .074, .464, .368, .561), ("logit_full", "normal", 1169, .247, .307, .639, .542, .730),
           ("logit_full", "stressed", 355, .504, .663, .817, .709, .877), ("logit_tuned", "calm", 1244, .088, .077, .443, .357, .539),
           ("logit_tuned", "normal", 1169, .247, .286, .616, .516, .693), ("logit_tuned", "stressed", 355, .504, .635, .761, .621, .844),
           ("random_forest", "calm", 1244, .088, .116, .537, .468, .619), ("random_forest", "normal", 1169, .247, .244, .676, .597, .760),
           ("random_forest", "stressed", 355, .504, .474, .773, .651, .848), ("vix_logit", "calm", 1244, .088, .114, .401, .322, .495),
           ("vix_logit", "normal", 1169, .247, .213, .539, .458, .623), ("vix_logit", "stressed", 355, .504, .403, .585, .413, .714)]
    regime = [{"model": m, "regime": r, "n": n, "prevalence": p, "mean_forecast": f, "roc_auc": a, "roc_auc_lo": lo, "roc_auc_hi": hi, "log_loss": .5, "brier": .2, "pr_auc": .4}
              for m, r, n, p, f, a, lo, hi in reg]
    groups = [{"model": "hist_gb", "group": "returns", "n_features": 4, "mean_delta": .0511, "delta_per_feature": .0128, "folds_positive": 10, "n_folds": 11},
              {"model": "hist_gb", "group": "implied_vol", "n_features": 4, "mean_delta": .0146, "delta_per_feature": .0037, "folds_positive": 10, "n_folds": 11},
              {"model": "logit_full", "group": "implied_vol", "n_features": 4, "mean_delta": .1674, "delta_per_feature": .0419, "folds_positive": 10, "n_folds": 11},
              {"model": "logit_full", "group": "returns", "n_features": 4, "mean_delta": .0699, "delta_per_feature": .0175, "folds_positive": 10, "n_folds": 11}]
    feats = [{"model": "hist_gb", "feature": "ret_21d", "mean_delta": .0355, "sd_across_folds": .0371, "folds_positive": 9, "n_folds": 11},
             {"model": "hist_gb", "feature": "vix_chg_5d", "mean_delta": .0107, "sd_across_folds": .0135, "folds_positive": 10, "n_folds": 11},
             {"model": "logit_full", "feature": "vix_level", "mean_delta": .1555, "sd_across_folds": .1309, "folds_positive": 10, "n_folds": 11}]
    return {"meta": {"regimes": {"calm_max": 15.0, "stressed_min": 25.0}}, "calibration": calibration,
            "regime_performance": regime, "group_importance": groups, "feature_importance": feats,
            "disclosures": ["Importance describes reliance, not causation."]}


def test_rq3_statements_match_what_the_real_output_shows():
    from riskplatform.reporting.tables import analysis_statements

    st = analysis_statements(_rq3_payload())
    cal = " ".join(st["calibration"])
    for m in ("hist_gb", "logit_full", "logit_tuned"):
        assert f"`{m}` is overconfident" in cal
    for m in ("random_forest", "har_logit", "vix_logit"):
        assert f"`{m}` is consistent with calibrated" in cal
    calm = next(x for x in st["regime"] if x.startswith("calm"))
    assert "for no model" in calm and "from below for `vix_logit`" in calm
    normal = next(x for x in st["regime"] if x.startswith("normal"))
    assert "`random_forest`" in normal and "`vix_logit`" not in normal.split(";")[0]
    stressed = next(x for x in st["regime"] if x.startswith("stressed"))
    assert "`logit_full`" in stressed and "`vix_logit`" not in stressed
    assert "18 regime intervals" in " ".join(st["regime"]) and "0.9 would exclude" in " ".join(st["regime"])
    d = " ".join(st["drivers"])
    assert "`hist_gb`: largest per-feature reliance on group `returns`" in d and "top single feature `ret_21d`" in d
    assert "`logit_full`: largest per-feature reliance on group `implied_vol`" in d


def test_rq3_section_and_findings_appear_only_with_the_payload():
    rd = _rd()
    assert "Not generated: run `riskplatform analyze`" in validation_report.render(rd)
    rd.analysis = _rq3_payload()
    rep = validation_report.render(rd)
    assert "Drivers, calibration and regime stability (RQ3)" in rep and "Not generated: run `riskplatform analyze`" not in rep
    assert "roc_auc_lo" in rep and "Importance describes reliance" in rep
    text = " ".join(validation_report.findings(rd)["finding"])
    assert "overconfident" in text and "`logit_full`" in text and "random_forest" not in text.split("overconfident")[1].split(".")[0]
    assert "Within calm-market days no model shows demonstrated ranking skill" in text
    import re
    assert not re.search(r"\|\s*nan\s*\|", rep, re.IGNORECASE)


def test_es_finding_fires_only_for_a_rejected_es_and_names_the_direction():
    rd = _rd(kupiec=(0.3, 0.28))
    t = rd.risk["table"]
    t["es_mean_dev"], t["es_test_p"], t["es_test_p_holm"] = [0.22, 0.01], [0.004, 0.62], [0.008, 0.62]
    text = " ".join(validation_report.findings(rd)["finding"])
    assert "`historical` understates expected shortfall at 99%" in text and "+22.0%" in text
    assert "fhs_gjr_garch` understates" not in text and "overstates" not in text
    t["es_mean_dev"] = [-0.2, 0.01]
    f = validation_report.findings(rd)
    row = f[f["finding"].str.contains("overstates")].iloc[0]
    assert row["severity"] == "Low"


# ------------------------------------------------------------------ drift section (numbers from a real `monitor` run)
def _drift_payload(status="ok", stale=False):
    feats = [("sector_avgcorr_21d", .804, .657, True, .087, -2.354, .95, .883, True),
             ("cpi_yoy", .733, .935, False, 0.0, .491, .233, .80, False),
             ("t10y2y_level", .665, .917, False, 0.0, -.716, .667, .583, False),
             ("dgs10_chg_5d", .271, .261, True, 0.0, .247, 1.0, 1.0, True),
             ("vix_level", .299, .760, False, 0.0, -.216, 1.0, 1.0, True)]
    latest = [{"feature": f, "ks": k, "ks_null_p95": t, "shifted": sh, "share_outside_range": o, "psi": 1.0, "mean_shift_sd": m, "power_up": pu,
                   "power_down": pd_, "detects_shift": ds, "out_of_range": o >= .05, "flagged": sh or o >= .05}
              for f, k, t, sh, o, m, pu, pd_, ds in feats]
    hist = [{"fold": f"wf_{y}", "n_days": 252, "n_features": 25, "n_shifted": s_, "n_out_of_range": o, "n_flagged": n, "share_flagged": n / 25, "share_blind": .08}
            for y, s_, o, n in [(2016, 0, 0, 0), (2017, 10, 6, 10), (2018, 0, 0, 0), (2020, 0, 3, 3), (2022, 7, 2, 8)]]
    return {"meta": {"window_days": 126, "alert_share": .25, "range_share": .05, "probe_sd": 2.0, "probe_power": .8,
                     "window_start": "2026-06-03T00:00:00", "window_end": "2026-12-01T00:00:00",
                     "reference_start": "2006-01-03T00:00:00", "reference_end": "2023-12-29T00:00:00"},
            "status": status, "data_age_bdays": 40 if stale else 1, "data_stale": stale, "max_data_age_bdays": 5,
            "share_flagged": .08, "latest": latest, "fold_history": hist, "notes": ["PSI is reported but not used to flag."]}


def test_drift_statements_match_the_real_output():
    from riskplatform.reporting.tables import drift_statements

    st = drift_statements(_drift_payload())
    text = " ".join(st)
    assert "2 of 5 features flagged" in text and "`sector_avgcorr_21d` flagged: KS 0.80 against a threshold of 0.66" in text
    assert "8.7% of days outside the training range" in text and "`dgs10_chg_5d` flagged" in text
    assert "`cpi_yoy` (up 23%, down 80%)" in text and "`t10y2y_level` (up 67%, down 58%)" in text and "`vix_level` (" not in text
    assert "wf_2017 (40%), wf_2022 (32%)" in text and "other 3 years at most 3 of 5" in text
    assert "WARNING" not in text
    assert "WARNING: The latest window is 40 business days old" in " ".join(drift_statements(_drift_payload(stale=True)))


def test_drift_section_and_findings_appear_only_with_the_payload():
    rd = _rd()
    assert "Not generated: run `riskplatform monitor`" in validation_report.render(rd)
    rd.drift = _drift_payload()
    rep = validation_report.render(rd)
    assert "**Input-drift monitoring**" in rep and "Not generated: run `riskplatform monitor`" not in rep and "wf_2017" in rep
    text = " ".join(validation_report.findings(rd)["finding"])
    assert "cannot reliably detect a shift in: `cpi_yoy`, `t10y2y_level`" in text and "`review`" not in text and "business days old" not in text
    rd.drift = _drift_payload(status="review", stale=True)
    t2 = validation_report.findings(rd)
    assert t2["finding"].str.contains("`review`").any() and t2["finding"].str.contains("40 business days old").any()
    import re
    assert not re.search(r"\|\s*nan\s*\|", rep, re.IGNORECASE)


def test_fixed_threshold_section_and_finding():
    rd = _rd()
    assert "fixed volatility threshold" not in validation_report.render(rd)
    block = _block(h1_win=False)
    block["prevalence"] = pd.Series([0.0, 0.35], index=["wf_2013", "wf_2014"])
    rd.fixed = {"level": 0.20, "block": block}
    rep = validation_report.render(rd)
    assert "Robustness: fixed volatility threshold (20% annualized)" in rep
    assert "years with no elevated days (wf_2013) have undefined PR-AUC" in rep
    text = " ".join(validation_report.findings(rd)["finding"])
    assert "H1 result (ML beats HAR) holds under the primary label but not under the fixed 20% volatility label" in text
    rd.fixed = {"level": 0.20, "block": _block(h1_win=True)}
    assert "under the fixed 20%" not in " ".join(validation_report.findings(rd)["finding"])


def _fixed_block_vix_wins():
    block = _block(h1_win=True)
    block["tests"] = pd.concat([block["tests"], pd.DataFrame([
        _test_row("hist_gb", "vix_logit", -0.035, -0.061, -0.010, 0.020),
        _test_row("logit_tuned", "vix_logit", -0.021, -0.047, 0.011, 0.144)])], ignore_index=True)
    block["tests"].loc[block["tests"]["model"].eq("random_forest") & block["tests"]["vs"].eq("vix_logit"),
                       ["pr_auc_diff", "ci_low", "ci_high", "p_boot_holm"]] = [-0.051, -0.095, -0.021, 0.006]
    return block


def test_benchmark_beating_ml_is_reported_when_significant_and_not_when_it_is_not():
    from riskplatform.reporting.tables import _losses
    block = _fixed_block_vix_wins()
    assert sorted(_losses(block["tests"], "vix_logit")) == ["hist_gb", "random_forest"]      # logit_tuned: CI crosses zero
    assert _losses(block["tests"], "har_logit") == [] and _losses(None, "vix_logit") == []
    rd = _rd()
    rd.fixed = {"level": 0.20, "block": block}
    f = " ".join(validation_report.findings(rd)["finding"])
    assert "Under the fixed 20% volatility label, the VIX-only model ranks elevated-volatility days significantly better than `hist_gb`, `random_forest`" in f
    s = " ".join(validation_report.exec_summary(rd))
    assert "Robustness, fixed 20% volatility label: H1 supported: logit_tuned, random_forest; H2 not supported" in s
    assert "The VIX-only model ranks significantly better than `hist_gb`, `random_forest` (Holm-adjusted)" in s
    rd.fixed = None
    assert "Robustness, fixed" not in " ".join(validation_report.exec_summary(rd))


def test_multiple_testing_count_includes_the_fixed_label_comparisons():
    import re
    rd = _rd()
    rd.trials = pd.DataFrame({"fits": [44, 33], "configs": [4, 3]}, index=["random_forest", "logit_tuned"])
    def n_tests(r):
        f = " ".join(validation_report.findings(r)["finding"])
        return int(re.search(r"and (\d+) formal comparisons", f).group(1))
    base = n_tests(rd)
    rd.fixed = {"level": 0.20, "block": _block()}
    assert n_tests(rd) == base + len(_block()["tests"]) + len(_block()["garch_tests"])


def test_static_report_text_matches_the_implemented_monitor_and_the_confirmed_revisions():
    text = " ".join(validation_report.MONITORING)
    assert "population-stability" not in text and "Kolmogorov-Smirnov" in text and "riskplatform monitor" in text
    d08 = next(r for r in validation_report.ISSUES if r[0] == "D-08")
    assert "not confirmed" not in d08[2] and "riskplatform revisions" in d08[2] and "no reload is allowed between freeze and holdout" in d08[4]


# ------------------------------------------------------------------ rule-generated holdout statements
def _holdout_payload(h1=True, ll_win=True, kupiec_near=True, es_bad=False):
    from riskplatform.reporting import holdout_view  # noqa: F401  (import check)
    tests = pd.DataFrame([
        _test_row("random_forest", "har_logit", 0.06, 0.02, 0.12, 0.006 if h1 else 0.4),
        _test_row("logit_tuned", "har_logit", 0.01, -0.03, 0.05, 0.4),
        _test_row("random_forest", "vix_logit", 0.01, -0.02, 0.04, 0.5, ll=-0.03, p_dm=0.004 if ll_win else 0.5),
    ])
    garch = pd.DataFrame([_test_row("random_forest", "garch_logit", 0.01, -0.02, 0.04, 0.5)])
    perf = pd.DataFrame({"sharpe": [0.743, 0.52, 0.60], "max_drawdown": [-0.19, -0.10, -0.12]},
                        index=["buy_hold", "ewma_vol_target", "model_random_forest"])
    ov = pd.DataFrame([{"model_rule": "model_random_forest", "vs": "ewma_vol_target", "sharpe_diff": 0.08, "ci_low": -0.2,
                        "ci_high": 0.3, "p_boot": 0.4, "p_holm": 0.6}])
    risk = pd.DataFrame([
        {"method": "normal_ewma", "conf": 0.99, "n": 500, "expected": 5.0, "exceptions": 14, "kupiec_p": 0.001, "es_mean_dev": 0.01,
         "es_test_p_holm": 0.02 if es_bad else 0.5},
        {"method": "fhs_gjr_garch", "conf": 0.99, "n": 500, "expected": 5.0, "exceptions": 11 if kupiec_near else 5,
         "kupiec_p": 0.0546 if kupiec_near else 0.9, "es_mean_dev": 0.0, "es_test_p_holm": 0.9},
    ])
    return {"first": "2024-01-02", "last": "2026-10-09", "cls": {"tests": tests, "garch_tests": garch},
            "overlay": {"performance": perf, "tests": ov}, "risk": risk}


def test_holdout_statements_report_each_hypothesis_and_compare_with_development():
    from riskplatform.reporting import holdout_view
    rd = _rd(holdout="# x\n")
    rd.holdout = _holdout_payload()
    text = "\n".join(holdout_view.statements(rd))
    for hid in ("H1", "H2", "H3", "H4"):
        assert f"**{hid}**" in text
    assert "Supported: random_forest" in text and "development" in text
    assert "`normal_ewma`" in text and "`fhs_gjr_garch` (11 exceptions, p = 0.055)" in text
    assert "buy_hold" in text and "0.743" in text


def test_holdout_statement_flags_a_verdict_that_does_not_repeat():
    from riskplatform.reporting import holdout_view
    rd = _rd(holdout="# x\n")
    rd.holdout = _holdout_payload(h1=False)               # development supports H1 (logit_tuned, RF); holdout does not
    assert any("different verdict" in s for s in holdout_view.statements(rd))
    sev = holdout_view.finding_rows(rd)
    assert any("H1" in f and "development but is not supported" in f for _, f, _ in sev)


def test_holdout_findings_cover_risk_outcomes_and_stay_quiet_without_holdout():
    from riskplatform.reporting import holdout_view
    rd = _rd(holdout="# x\n")
    assert holdout_view.statements(rd) == [] and holdout_view.finding_rows(rd) == [] and holdout_view.exec_items(rd) == []
    rd.holdout = _holdout_payload(es_bad=True)
    rows = holdout_view.finding_rows(rd)
    assert any(s == "High" and "Kupiec rejects" in f and "normal_ewma" in f for s, f, _ in rows)
    assert any(s == "High" and "expected shortfall is understated" in f for s, f, _ in rows)
    assert any("close to rejection" in f for _, f, _ in rows)


def test_holdout_section_and_findings_appear_in_the_report_and_unverified_holdout_says_so():
    rd = _rd(holdout="# Final holdout results\n\n## Power\n\ntext\n")
    rd.holdout = _holdout_payload()
    rep = validation_report.render(rd)
    sec9 = rep.split("## 9. Final holdout results")[1].split("## 10.")[0]
    assert "Outcome (rule-generated" in sec9 and "**H1**" in sec9
    assert "Kupiec rejects" in rep.split("## 7.")[1].split("## 8.")[0]
    assert any("Final holdout (2024-01-02 to 2026-10-09" in s for s in validation_report.exec_summary(rd))
    rd2 = _rd(holdout="# Final holdout results\n\n## Power\n\ntext\n")
    rd2.holdout_note = "Recomputed tables differ from the frozen holdout record (VaR/ES backtest), so no rule-based holdout statements were made."
    assert "Recomputed tables differ" in validation_report.render(rd2)


def test_recomputed_tables_are_checked_against_the_frozen_record():
    from riskplatform.reporting import holdout_view
    from riskplatform.validation.holdout import _md
    p = _holdout_payload()
    risk = p["risk"].assign(basel_green=0.0, basel_yellow=0.0, basel_red=0.0)
    cls = {"fold_mean": pd.DataFrame({"pr_auc": [0.5]}, index=["m"]), "tests": p["cls"]["tests"], "garch_tests": p["cls"]["garch_tests"]}
    ov = {"performance": p["overlay"]["performance"], "tests": p["overlay"]["tests"].assign(x=1)}
    ov["tests"] = ov["tests"].drop(columns="x")
    md = "\n".join([_md(cls["fold_mean"]), _md(cls["tests"], 4), _md(cls["garch_tests"], 4), _md(ov["performance"]),
                    _md(ov["tests"].set_index(["model_rule", "vs"])), _md(risk.drop(columns=["basel_green", "basel_yellow", "basel_red"]))])
    assert holdout_view.verify_against_record(md, cls, ov, risk) == []
    assert holdout_view.verify_against_record(md.replace("0.5", "0.6", 1), cls, ov, risk)
    assert holdout_view.holdout_dates("*Holdout: 2024-01-02 to 2026-10-09; evaluated exactly once.*") == ("2024-01-02", "2026-10-09")


def test_holdout_length_in_the_limitations_comes_from_the_recorded_dates():
    rd = _rd(holdout="# Final holdout results\n\n*Holdout: 2024-01-02 to 2026-11-23; evaluated exactly once.*\n")
    line = next(x for x in validation_report.limits(rd) if "holdout is short" in x)
    assert "(2024-01-02 to 2026-11-23, 2.9 years)" in line and "{span}" not in line
    rd2 = _rd(holdout=None)
    assert "{span}" not in "".join(validation_report.limits(rd2))
    assert "two years" not in validation_report.render(rd)
