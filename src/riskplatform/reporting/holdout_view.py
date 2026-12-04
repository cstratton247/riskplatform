"""Rule-generated statements about the final holdout.

The frozen holdout report holds tables only. Everything here is computed from those same tables with the same
thresholds as the development scorecard, so the words cannot drift from the numbers. The tables are recomputed from
the saved holdout predictions and checked against the frozen record first; if they differ, no statement is made.
"""
from __future__ import annotations

import re

import pandas as pd

from riskplatform.validation.holdout import _md

from .tables import ALPHA, scorecard

NEAR = 0.10                       # a Kupiec p-value below this but not significant is reported as close to rejection


def holdout_dates(md: str) -> tuple[str, str] | None:
    m = re.search(r"\*Holdout: (\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2});", md)
    return (m.group(1), m.group(2)) if m else None


def verify_against_record(md: str, cls: dict, overlay: dict, risk: pd.DataFrame) -> list[str]:
    """Names of recomputed tables that do not appear verbatim in the frozen holdout report (empty means they match)."""
    checks = {
        "classification metrics": _md(cls["fold_mean"]),
        "pre-declared comparisons": _md(cls["tests"], 4),
        "overlay performance": _md(overlay["performance"]),
        "Sharpe differences": _md(overlay["tests"].set_index(["model_rule", "vs"])),
        "VaR/ES backtest": _md(risk.drop(columns=["basel_green", "basel_yellow", "basel_red"])),
    }
    if "garch_tests" in cls:
        checks["GARCH comparisons"] = _md(cls["garch_tests"], 4)
    return [name for name, text in checks.items() if text not in md]


def _scorecards(rd) -> tuple[pd.DataFrame, pd.DataFrame]:
    q, pm = rd.primary_q, rd.cfg["overlay"]["primary_model"]
    h = rd.holdout
    holdout = scorecard({q: h["cls"]["tests"]}, {q: h["cls"]["garch_tests"]} if "garch_tests" in h["cls"] else {},
                        h["overlay"]["tests"], q, None, pm)
    dev = scorecard({k: b["tests"] for k, b in rd.q.items()}, {k: b["garch_tests"] for k, b in rd.q.items() if "garch_tests" in b},
                    rd.overlay["tests"] if rd.overlay else None, q, rd.sensitivity_q, pm)
    return holdout, dev


def _supported(text: str) -> bool:
    return str(text).startswith("Supported")


def _models(text: str) -> set[str]:
    return set(re.findall(r"[a-z_]+", text.split(":", 1)[1])) if _supported(text) and ":" in text else set()


def _ll_wins(tests: pd.DataFrame | None, bench: str) -> list[str]:
    if tests is None or tests.empty:
        return []
    t = tests[tests["vs"] == bench]
    return sorted(t[(t["logloss_diff"] < 0) & (t["p_dm_holm"] < ALPHA)]["model"])


def _pairs(rd):
    hs, dv = _scorecards(rd)
    for (h, hrow), (_, drow) in zip(hs.iterrows(), dv.iterrows(), strict=False):
        yield h.split(":")[0], h.split(": ", 1)[1], hrow.iloc[0], drow.iloc[0]


def _risk_facts(rd) -> dict:
    r = rd.holdout["risk"]
    t99 = r[r["conf"] == 0.99]
    rej = sorted(t99[t99["kupiec_p"] < ALPHA]["method"])
    near = t99[(t99["kupiec_p"] >= ALPHA) & (t99["kupiec_p"] < NEAR)]
    es = r[(r["es_test_p_holm"] < ALPHA) & (r["es_mean_dev"] > 0)]
    return {"n": int(r["n"].iloc[0]), "expected99": float(t99["expected"].iloc[0]), "rejected": rej, "near": near, "es": es}


def statements(rd) -> list[str]:
    """Verdict lines for Section 9, one per pre-declared hypothesis plus probability quality, overlay and risk."""
    if not rd.holdout:
        return []
    out = []
    for hid, text, hv, dv in _pairs(rd):
        same = _supported(hv) == _supported(dv)
        out.append(f"**{hid}** ({text}): holdout {hv}; development {dv}; "
                   + ("same verdict." if same else "**different verdict.**"))
    h = rd.holdout
    ll_h = _ll_wins(h["cls"]["tests"], "vix_logit")
    ll_d = _ll_wins(rd.q[rd.primary_q]["tests"], "vix_logit") if rd.primary_q in rd.q else []
    if ll_h or ll_d:
        out.append("Log loss against the VIX-only model (Diebold-Mariano, Holm-adjusted): significantly better models on the holdout: "
                   + (", ".join(f"`{m}`" for m in ll_h) or "none") + "; in development: " + (", ".join(f"`{m}`" for m in ll_d) or "none") + ".")
    perf, pm = h["overlay"]["performance"], f"model_{rd.cfg['overlay']['primary_model']}"
    if pm in perf.index and "buy_hold" in perf.index:
        best = perf["sharpe"].idxmax()
        out.append(f"Overlay on the holdout (net of costs): highest net Sharpe is `{best}` ({perf.loc[best, 'sharpe']:.3f}); `{pm}` {perf.loc[pm, 'sharpe']:.3f}, "
                   f"max drawdown {perf.loc[pm, 'max_drawdown']:.1%} against {perf.loc['buy_hold', 'max_drawdown']:.1%} for buy-and-hold "
                   f"(net Sharpe {perf.loc['buy_hold', 'sharpe']:.3f}).")
    f = _risk_facts(rd)
    line = (f"VaR on the holdout ({f['n']} days; about {f['expected99']:.1f} exceptions expected at 99%): methods rejected by Kupiec at 99%: "
            + (", ".join(f"`{m}`" for m in f["rejected"]) or "none") + ".")
    if len(f["near"]):
        line += " Close to rejection (p < 0.10): " + ", ".join(
            f"`{r.method}` ({int(r.exceptions)} exceptions, p = {r.kupiec_p:.3f})" for r in f["near"].itertuples()) + "."
    if len(f["es"]):
        line += " Expected shortfall understated (Holm-adjusted bootstrap p < 0.05): " + ", ".join(
            f"`{r.method}` at {r.conf:.0%} (realized loss {r.es_mean_dev:+.1%} above predicted on exception days, p = {r.es_test_p_holm:.3f})"
            for r in f["es"].itertuples()) + "."
    out.append(line)
    return out


def exec_items(rd) -> list[str]:
    if not rd.holdout:
        return []
    first, last = rd.holdout["first"], rd.holdout["last"]
    pairs = list(_pairs(rd))
    items = [f"Final holdout ({first} to {last}, evaluated once): " + "; ".join(f"{hid} {hv[0].lower() + hv[1:]}" for hid, _, hv, _ in pairs) + "."]
    same = [hid for hid, _, hv, dv in pairs if _supported(hv) == _supported(dv)]
    diff = [hid for hid, _, hv, dv in pairs if _supported(hv) != _supported(dv)]
    items.append("Development verdicts " + ("repeated on the holdout for " + ", ".join(same) if same else "repeated for none")
                 + ("; not repeated for " + ", ".join(diff) if diff else "") + ".")
    return items


def finding_rows(rd) -> list[tuple[str, str, str]]:
    """(severity, finding, recommendation) rows for the holdout."""
    if not rd.holdout:
        return []
    rows = []
    for hid, text, hv, dv in _pairs(rd):
        if _supported(dv) and not _supported(hv):
            rows.append(("Medium", f"{hid} ({text}) was supported in development but is not supported on the untouched holdout.",
                         f"Do not present {hid} as a confirmed result; report it as development-only evidence."))
        elif _supported(hv) and not _supported(dv):
            rows.append(("Medium", f"{hid} ({text}) is supported on the holdout but was not in development.",
                         f"Treat {hid} as suggestive: it was not the development result, and the holdout is short."))
        elif _supported(hv) and _models(hv) != _models(dv):
            rows.append(("Low", f"{hid} holds on the holdout for {', '.join(sorted(_models(hv)))} only (development: {', '.join(sorted(_models(dv)))}).",
                         f"Claim {hid} only for the models that hold in both periods."))
    f = _risk_facts(rd)
    if f["rejected"]:
        rows.append(("High", "On the holdout, Kupiec rejects at 99% VaR: " + ", ".join(f"`{m}`" for m in f["rejected"]) + ".",
                     "Do not use the rejected methods for 99% limits without a multiplier or recalibration."))
    if len(f["near"]):
        rows.append(("Low", "On the holdout, " + ", ".join(f"`{r.method}` ({int(r.exceptions)} exceptions against {r.expected:.1f} expected, Kupiec p = {r.kupiec_p:.3f})"
                                                           for r in f["near"].itertuples()) + " at 99% is close to rejection.",
                     "Watch the exception count; the holdout is too short to separate a real shift from noise."))
    if len(f["es"]):
        rows.append(("High", "On the holdout, expected shortfall is understated by " + ", ".join(f"`{r.method}` at {r.conf:.0%}" for r in f["es"].itertuples())
                     + " (Holm-adjusted bootstrap p < 0.05).", "Do not use these methods' ES for capital or limits without a scaling factor."))
    return rows
