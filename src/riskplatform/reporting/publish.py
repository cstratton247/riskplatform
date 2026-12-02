"""Turns report inputs into JSON documents stored in serve.result for the API."""
from __future__ import annotations

import json
import math
from datetime import date, datetime

import numpy as np
import pandas as pd
from .data import ReportData
from .model_dev import dq_summary  # noqa: F401  (kept for symmetry with the documents)
from .tables import scorecard
from .validation_report import exec_summary, findings


def to_jsonable(obj):
    """Recursively convert pandas/numpy/date objects to plain JSON types (NaN/inf -> null)."""
    if obj is None:
        return None
    if isinstance(obj, pd.DataFrame):
        return frame_to_records(obj)
    if isinstance(obj, pd.Series):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return obj if isinstance(obj, str) else str(obj)


def frame_to_records(df: pd.DataFrame, index: bool = True) -> list[dict]:
    d = df.reset_index() if index else df.copy()
    d.columns = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in d.columns]
    return [{k: to_jsonable(v) for k, v in row.items()} for row in d.to_dict("records")]


def build_payloads(rd: ReportData) -> dict[str, dict]:
    meta = {"generated_utc": rd.generated_utc, "git_sha": rd.git_sha}
    out: dict[str, dict] = {}
    if rd.q:
        by_q = {}
        for q, b in rd.q.items():
            by_q[f"{q:.2f}"] = {
                "fold_mean": frame_to_records(b["fold_mean"]),
                "per_fold_pr_auc": frame_to_records(b["per_fold_pr_auc"]),
                "prevalence": to_jsonable(b["prevalence"]),
                "tests": frame_to_records(b["tests"], index=False),
                "garch_tests": frame_to_records(b["garch_tests"], index=False) if "garch_tests" in b else None,
            }
        sc = scorecard({q: b["tests"] for q, b in rd.q.items()},
                       {q: b["garch_tests"] for q, b in rd.q.items() if "garch_tests" in b},
                       rd.overlay["tests"] if rd.overlay else None, rd.primary_q, rd.sensitivity_q,
                       rd.cfg["overlay"]["primary_model"])
        out["model_comparison"] = {"meta": meta, "primary_quantile": rd.primary_q, "by_quantile": by_q,
                                   "scorecard": frame_to_records(sc),
                                   "executive_summary": exec_summary(rd),
                                   "findings": frame_to_records(findings(rd), index=False)}
    if rd.overlay:
        o = rd.overlay
        out["overlay"] = {"meta": meta, "window": list(o["window"]), "performance": frame_to_records(o["performance"]),
                          "tests": frame_to_records(o["tests"], index=False),
                          "sensitivity": frame_to_records(o["sensitivity"], index=False),
                          "episodes": frame_to_records(o["episodes"])}
        if o.get("returns") is not None:
            weekly = (1 + o["returns"]).cumprod().resample("W-FRI").last().dropna().rename_axis("date")
            out["overlay"]["cumulative"] = frame_to_records(weekly)           # growth of $1, weekly
    if rd.risk:
        r = rd.risk
        out["risk"] = {"meta": meta, "portfolio": rd.cfg["risk"]["portfolio"], "backtest": frame_to_records(r["table"], index=False),
                       "metrics": to_jsonable(r["metrics"]), "replays": frame_to_records(r["replays"]),
                       "joint_shocks": {n: {"shocks": s, "portfolio_return": loss} for n, (s, loss) in r["joint"].items()},
                       "beta_shock": r["beta_shock"], "betas": r["betas"], "stress": to_jsonable(r["stress"]),
                       "monte_carlo": to_jsonable(r["mc"]), "coverage": [r["port_first"], r["port_last"]]}
    d = rd.dq
    out["data_quality"] = {
        "meta": meta, "n_checks": int(len(d)), "n_failed": int((~d["passed"]).sum()) if not d.empty else 0,
        "failed": frame_to_records(d[~d["passed"]], index=False) if not d.empty else [],
        "price_coverage": list(rd.price_coverage)}
    if rd.manifest:
        m = rd.manifest
        out["freeze"] = {"meta": meta, "freeze_id": m["freeze_id"], "git_sha": m["git_sha"], "created_utc": m["created_utc"],
                         "hypotheses": m["hypotheses"], "holdout_start": m["holdout_start"],
                         "holdout_evaluated": rd.holdout_md is not None}
    return out


def store_result(engine, key: str, payload: dict, git_sha: str | None, run_id: int | None = None) -> None:
    """Upsert one JSON document into serve.result."""
    from sqlalchemy import text

    with engine.begin() as conn:
        conn.execute(
            text("insert into serve.result (key, payload, git_sha, run_id) values (:k, cast(:p as jsonb), :g, :r) "
                 "on conflict (key) do update set payload = excluded.payload, created_at = now(), "
                 "git_sha = excluded.git_sha, run_id = excluded.run_id"),
            {"k": key, "p": json.dumps(to_jsonable(payload)), "g": git_sha, "r": run_id})


def publish_results(engine, rd: ReportData, run_id: int | None = None) -> list[str]:
    payloads = build_payloads(rd)
    for key, payload in payloads.items():
        store_result(engine, key, payload, rd.git_sha, run_id)
    return sorted(payloads)
