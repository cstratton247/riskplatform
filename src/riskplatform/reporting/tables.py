"""Markdown helpers and rule-based statements for the generated documents. Database-free.

Every claim about results is produced from a table by a rule here, never typed by hand, so the
documents cannot drift from the numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ALPHA = 0.05


def fmt(x, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if isinstance(x, (float, np.floating)):
        return f"{x:.{nd}f}"
    return str(x)


def md_table(df: pd.DataFrame, nd: int = 3, index: bool = True) -> str:
    d = df.reset_index() if index else df.copy()
    d.columns = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in d.columns]
    head = "| " + " | ".join(d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(fmt(v, nd) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows]) + "\n"


def bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items) + "\n"


def pr_verdict(row) -> str:
    """Verdict for a fold-mean PR-AUC comparison row (positive difference favors `model`)."""
    lo, hi, p = row["ci_low"], row["ci_high"], row["p_boot_holm"]
    if lo > 0:
        return "supported (CI excludes zero in favor of the model; significant after Holm)" if p < ALPHA \
            else "CI excludes zero in favor of the model, but not significant after Holm correction"
    if hi < 0:
        return "favors the benchmark (CI excludes zero)"
    return "not distinguishable from zero"


def comparison_lines(tests: pd.DataFrame) -> list[str]:
    out = []
    for r in tests.to_dict("records"):
        ll = "favors the model" if r["logloss_diff"] < 0 else "favors the benchmark"
        sig = "significant" if r["p_dm_holm"] < ALPHA else "not significant"
        out.append(
            f"`{r['model']}` vs `{r['vs']}`: PR-AUC difference {r['pr_auc_diff']:+.3f} "
            f"(95% CI {r['ci_low']:+.3f} to {r['ci_high']:+.3f}; Holm p = {r['p_boot_holm']:.3f}) - {pr_verdict(r)}. "
            f"Log-loss difference {r['logloss_diff']:+.4f} ({ll}; DM Holm p = {r['p_dm_holm']:.3f}, {sig})."
        )
    return out


def _wins(tests: pd.DataFrame | None, benchmark: str) -> list[str]:
    if tests is None or tests.empty:
        return []
    t = tests[tests["vs"] == benchmark]
    ok = t[(t["pr_auc_diff"] > 0) & (t["ci_low"] > 0) & (t["p_boot_holm"] < ALPHA)]
    return list(ok["model"])


def _losses(tests: pd.DataFrame | None, benchmark: str) -> list[str]:
    """Models the benchmark beats on PR-AUC: negative difference, interval entirely below zero, significant after Holm."""
    if tests is None or tests.empty:
        return []
    t = tests[tests["vs"] == benchmark]
    bad = t[(t["pr_auc_diff"] < 0) & (t["ci_high"] < 0) & (t["p_boot_holm"] < ALPHA)]
    return sorted(bad["model"])


def scorecard(tests: dict, garch: dict, overlay_tests: pd.DataFrame | None, primary_q: float,
              sensitivity_q: float | None, primary_model: str = "random_forest") -> pd.DataFrame:
    """Pre-declared hypotheses H1-H4 evaluated by rule. `tests`/`garch` map quantile -> DataFrame."""
    rows = []
    sens_col = f"q={sensitivity_q:.2f} (robustness)" if sensitivity_q is not None else "robustness"
    for hid, bench, text in (("H1", "har_logit", "ML beats HAR-logit (fold-mean PR-AUC)"),
                             ("H2", "vix_logit", "ML beats VIX-only (fold-mean PR-AUC)")):
        main = _wins(tests.get(primary_q), bench)
        sens = _wins(tests.get(sensitivity_q), bench) if sensitivity_q in tests else None
        rows.append({"hypothesis": f"{hid}: {text}",
                     f"q={primary_q:.2f} (primary)": "Supported: " + ", ".join(main) if main else "Not supported",
                     sens_col: ("n/a" if sens is None else
                                                            ("Supported: " + ", ".join(sens) if sens else "Not supported"))})
    g = garch.get(primary_q)
    gm = []
    if g is not None and not g.empty:
        gm = list(g[(g["pr_auc_diff"] > 0) & (g["ci_low"] > 0) & (g["p_boot_holm"] < ALPHA)]["model"])
    g2 = garch.get(sensitivity_q)
    g2m = [] if g2 is None or g2.empty else list(
        g2[(g2["pr_auc_diff"] > 0) & (g2["ci_low"] > 0) & (g2["p_boot_holm"] < ALPHA)]["model"])
    rows.append({"hypothesis": "H4: ML beats GJR-GARCH (added after first results; own family)",
                 f"q={primary_q:.2f} (primary)": "Supported: " + ", ".join(gm) if gm else "Not supported",
                 sens_col: "n/a" if g2 is None else
                 ("Supported: " + ", ".join(g2m) if g2m else "Not supported")})
    h3 = "n/a"
    if overlay_tests is not None and not overlay_tests.empty:
        r = overlay_tests[(overlay_tests["model_rule"] == f"model_{primary_model}")
                          & (overlay_tests["vs"] == "ewma_vol_target")]
        if not r.empty:
            r = r.iloc[0]
            h3 = (f"Supported (Sharpe diff {r['sharpe_diff']:+.3f}, Holm p {r['p_holm']:.3f})"
                  if r["sharpe_diff"] > 0 and r["p_holm"] < ALPHA else
                  f"Not supported (Sharpe diff {r['sharpe_diff']:+.3f}, 95% CI {r['ci_low']:+.3f} to "
                  f"{r['ci_high']:+.3f}, Holm p {r['p_holm']:.3f})")
    rows.append({"hypothesis": "H3: model overlay beats EWMA overlay on net Sharpe",
                 f"q={primary_q:.2f} (primary)": h3, sens_col: "not run"})
    return pd.DataFrame(rows).set_index("hypothesis")


# ----------------------------------------------------------------------------- RQ3 (analysis payload)
def _frame(a: dict, key: str) -> pd.DataFrame:
    return pd.DataFrame(a.get(key) or [])


def analysis_statements(a: dict) -> dict[str, list[str]]:
    """Rule-based statements from the stored RQ3 payload. Nothing here is typed by hand."""
    out: dict[str, list[str]] = {"calibration": [], "regime": [], "drivers": []}
    cal = _frame(a, "calibration")
    for r in cal.itertuples():
        iv = f"slope {r.slope:.2f}, 95% interval {r.slope_lo:.2f} to {r.slope_hi:.2f}"
        if r.slope_hi < 1:
            out["calibration"].append(f"`{r.model}` is overconfident ({iv}; entirely below 1).")
        elif r.slope_lo > 1:
            out["calibration"].append(f"`{r.model}` is underconfident ({iv}; entirely above 1).")
        else:
            out["calibration"].append(f"`{r.model}` is consistent with calibrated ({iv}; the interval contains 1).")
    reg = _frame(a, "regime_performance")
    if not reg.empty and "roc_auc_lo" in reg:
        for name in ("calm", "normal", "stressed"):
            g = reg[reg["regime"] == name]
            if g.empty:
                continue
            up = [m for m, lo in zip(g["model"], g["roc_auc_lo"]) if pd.notna(lo) and lo > 0.5]
            down = [m for m, hi in zip(g["model"], g["roc_auc_hi"]) if pd.notna(hi) and hi < 0.5]
            n = int(g["n"].iloc[0])
            parts = [f"ROC-AUC interval excludes 0.5 from above for {', '.join(f'`{m}`' for m in up) or 'no model'}"]
            if down:
                parts.append(f"from below for {', '.join(f'`{m}`' for m in down)}")
            out["regime"].append(f"{name} days (n = {n:,}, base rate {g['prevalence'].iloc[0]:.1%}): " + "; ".join(parts) + ".")
        k = int(reg["roc_auc_lo"].notna().sum())
        out["regime"].append(f"{k} regime intervals were examined; at 95% about {0.05 * k:.1f} would exclude 0.5 by chance alone.")
    gi, fi = _frame(a, "group_importance"), _frame(a, "feature_importance")
    for m in (gi["model"].unique() if not gi.empty else []):
        g = gi[gi["model"] == m].sort_values("delta_per_feature", ascending=False).iloc[0]
        line = (f"`{m}`: largest per-feature reliance on group `{g['group']}` "
                f"(log-loss rise {g['delta_per_feature']:.4f} per feature; positive in {int(g['folds_positive'])} of {int(g['n_folds'])} years)")
        if not fi.empty:
            f = fi[fi["model"] == m].sort_values("mean_delta", ascending=False).iloc[0]
            line += f"; top single feature `{f['feature']}` ({f['mean_delta']:.4f}, positive in {int(f['folds_positive'])} of {int(f['n_folds'])})"
        out["drivers"].append(line + ".")
    return out


def drift_statements(d: dict) -> list[str]:
    """Rule-based statements from the stored drift payload (`riskplatform monitor`)."""
    meta = d["meta"]
    latest, hist = pd.DataFrame(d["latest"]), pd.DataFrame(d["fold_history"])
    day = lambda x: str(x)[:10]
    k, n = int(latest["flagged"].sum()), len(latest)
    out = [(f"Latest window {day(meta['window_start'])} to {day(meta['window_end'])} ({meta['window_days']} days) against the "
           f"training period {day(meta['reference_start'])} to {day(meta['reference_end'])}: status `{d['status']}`; {k} of {n} "
           f"features flagged ({k / n:.0%}); review at {meta['alert_share']:.0%}. About 5% of features ({0.05 * n:.1f} of {n}) are "
           "expected to be flagged by chance when nothing has changed.")]
    for r in latest[latest["flagged"]].sort_values("ks", ascending=False).itertuples():
        extra = f", {r.share_outside_range:.1%} of days outside the training range" if r.share_outside_range and r.share_outside_range > 0 else ""
        out.append(f"`{r.feature}` flagged: KS {r.ks:.2f} against a threshold of {r.ks_null_p95:.2f}{extra}; mean shift {r.mean_shift_sd:+.1f} sd.")
    blind = latest[~latest["detects_shift"]]
    if len(blind):
        out.append(f"The monitor lacks power (below {meta['probe_power']:.0%}) to detect a {meta['probe_sd']:g}-sd shift in: "
                   + ", ".join(f"`{r.feature}` (up {r.power_up:.0%}, down {r.power_down:.0%})" for r in blind.itertuples()) + ".")
    if not hist.empty:
        hit = hist[hist["share_flagged"] >= meta["alert_share"]]
        rest = hist[hist["share_flagged"] < meta["alert_share"]]
        out.append("Over development years the review threshold would have been reached in "
                   + (", ".join(f"{r.fold} ({r.share_flagged:.0%})" for r in hit.itertuples()) or "no year")
                   + (f"; in the other {len(rest)} years at most {int(rest['n_flagged'].max())} of {n} features were flagged." if len(rest) else "."))
    age = d.get("data_age_bdays")
    if age is not None:
        out.append(("WARNING: " if d.get("data_stale") else "") + f"The latest window is {age} business day{'' if age == 1 else 's'} old (limit {d['max_data_age_bdays']}).")
    return out
