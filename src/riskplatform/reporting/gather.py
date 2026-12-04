"""Collects report inputs from the database by re-using the project's own analysis code."""
from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from riskplatform.features.compute import FEATURE_DEFS
from riskplatform.features.pit import pit_daily
from riskplatform.features.store import load_macro, load_prices
from riskplatform.models.learners import full_ladder
from riskplatform.risk import stress as rs
from riskplatform.risk.stress import portfolio_returns
from riskplatform.strategy import overlay as ov
from riskplatform.validation import freeze as fz
from riskplatform.validation.holdout import overlay_tables, risk_tables
from riskplatform.validation.report import fold_mean_table, pairwise_tests
from riskplatform.validation.store import label_name, load_predictions
from riskplatform.validation.walkforward import evaluate

from .data import ReportData


def _dq(engine) -> pd.DataFrame:
    q = text(
        "select r.pipeline_name as pipeline, d.check_name, d.severity, d.passed, d.entity, d.details::text as details "
        "from ops.dq_check_result d join ops.pipeline_run r using (run_id) "
        "where r.run_id in (select max(run_id) from ops.pipeline_run "
        "where pipeline_name in ('load_prices', 'load_macro') group by pipeline_name)")
    with engine.connect() as conn:
        rows = conn.execute(q).fetchall()
    return pd.DataFrame(rows, columns=["pipeline", "check_name", "severity", "passed", "entity", "details"])


def _quantile_block(engine, cfg: dict, quantile: float) -> dict | None:
    c = copy.deepcopy(cfg)
    c["target"]["threshold_quantile"] = quantile
    return _label_block(engine, c, cfg)


def _fixed_block(engine, cfg: dict) -> dict | None:
    level = cfg["target"].get("fixed_threshold_robustness")
    if level is None:
        return None
    c = copy.deepcopy(cfg)
    c["target"]["fixed_threshold"] = level
    block = _label_block(engine, c, cfg)
    return None if block is None else {"level": float(level), "block": block}


def _label_block(engine, c: dict, cfg: dict) -> dict | None:
    try:
        preds = load_predictions(engine, c)
    except RuntimeError:
        return None
    metrics = evaluate(preds)
    per_fold = metrics[metrics["scope"] != "pooled"]
    block = {
        "fold_mean": fold_mean_table(metrics),
        "per_fold_pr_auc": per_fold.pivot(index="scope", columns="model", values="pr_auc"),
        "prevalence": per_fold[per_fold["model"] == "prevalence"].set_index("scope")["prevalence"],
        "tests": pairwise_tests(preds, cfg["stats"]),
        "preds": preds,
    }
    if "garch_logit" in set(preds["model"]):
        ml = [m for m in ("logit_tuned", "hist_gb", "random_forest") if m in set(preds["model"])]
        block["garch_tests"] = pairwise_tests(preds, cfg["stats"], pairs=[(m, "garch_logit") for m in ml])
    return block


def _overlay(engine, cfg: dict, preds: pd.DataFrame) -> dict:
    o, v = cfg["overlay"], cfg["validation"]
    prices = load_prices(engine, [o["instrument"], "^VIX"])
    spy = prices[o["instrument"]]["adj_close"]
    spy_ret, vix = spy.pct_change(), prices["^VIX"]["close"]
    cash = pit_daily(load_macro(engine, ["DFF"])["DFF"], spy.index).shift(1) / 100 / 252
    start, end = f"{v['test_years'][0]}-01-01", f"{v['test_years'][1]}-12-31"
    tables = overlay_tables(spy_ret, vix, cash, preds, cfg, start, end)
    names = [o["primary_model"], o["secondary_model"]]
    probs = {m: preds[preds["model"] == m].set_index("as_of_date")["prob"] for m in names}
    w = ov.build_weights(spy_ret, vix, probs, o["target_vol"], o["max_weight"], o["ewma_lambda"])
    bt = ov.run_backtest(w, spy_ret, cash, o["execution_lag_days"], o["cost_bps_base"], start, end,
                         f"model_{o['primary_model']}")
    tables["episodes"] = ov.episode_table(bt, o["episodes"])
    tables["window"] = (str(bt["returns"].index[0].date()), str(bt["returns"].index[-1].date()))
    return tables


def _risk(engine, cfg: dict) -> dict:
    import time

    import numpy as np

    from riskplatform.models.garch import fit_gjr, next_variance, variance_path
    from riskplatform.risk import var_es as ve

    rc = cfg["risk"]
    w = rc["portfolio"]
    end = pd.Timestamp(rc["backtest_end"])
    tickers = sorted(set(w) | {"SPY"})
    prices = load_prices(engine, tickers)
    rets = pd.DataFrame({t: prices[t]["adj_close"] for t in tickers}).pct_change().loc[:end]
    port = portfolio_returns(rets, w).dropna()
    cash = pit_daily(load_macro(engine, ["DFF"])["DFF"], port.index).shift(1) / 100 / 252
    st = rc["stress"]
    beta = rs.betas(rets[list(w)], rets["SPY"])
    cov = rets[list(w)].dropna().cov()
    x = port.to_numpy() * 100
    params = fit_gjr(x)
    h = variance_path(x, params, float(np.var(x)))
    t0 = time.perf_counter()
    mv, me = ve.gjr_monte_carlo(params, float(next_variance(x, params, h)[-1]), (x / np.sqrt(h))[-rc["window"]:],
                                0.99, rc["mc_horizon_days"], rc["mc_paths"])
    return {
        "table": risk_tables(port, cfg, rc["backtest_start"], rc["backtest_end"]),
        "metrics": rs.portfolio_metrics(rets[list(w)], w, rets["SPY"], cash),
        "replays": rs.replay(port, rets["SPY"], st["replays"]),
        "joint": {n: (s, rs.joint_shock_loss(w, s)) for n, s in st.get("joint_shocks", {}).items()},
        "beta_shock": rs.equity_shock_loss(w, beta, st["equity_shock"]),
        "betas": beta.to_dict(),
        "stress": {"baseline": rs.stressed_normal_var_es(cov, w, 0.99),
                   "stressed": rs.stressed_normal_var_es(cov, w, 0.99, st["vol_multiplier"], st["correlation_blend"])},
        "mc": {"var": mv, "es": me, "seconds": time.perf_counter() - t0, "paths": rc["mc_paths"],
               "horizon": rc["mc_horizon_days"], "as_of": str(port.index[-1].date())},
        "port_first": str(port.index[0].date()), "port_last": str(port.index[-1].date()),
    }


def _stored(engine, key: str) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(text("select payload from serve.result where key = :k"), {"k": key}).fetchone()
    return row[0] if row else None


def _analysis(engine) -> dict | None:
    """The RQ3 payload stored by `riskplatform analyze`, or None if that has not been run."""
    return _stored(engine, "analysis_rq3")


def _holdout(engine, cfg: dict, repo: Path, md: str | None) -> tuple[dict | None, str | None]:
    """Recompute the holdout tables from the saved predictions and keep them only if they match the frozen record."""
    from riskplatform.validation.holdout import classification_tables

    from .holdout_view import holdout_dates, verify_against_record

    if md is None:
        return None, None
    out = repo / "artifacts" / "holdout"
    pred_path, risk_path = out / "predictions.csv", out / "var_backtest.csv"
    dates = holdout_dates(md)
    if dates is None or not pred_path.exists() or not risk_path.exists():
        return None, "artifacts/holdout/ is incomplete, so no rule-based holdout statements were made."
    preds = pd.read_csv(pred_path, parse_dates=["as_of_date"])
    cls = classification_tables(preds, cfg)
    risk = pd.read_csv(risk_path)
    o = cfg["overlay"]
    prices = load_prices(engine, [o["instrument"], "^VIX"])
    spy = prices[o["instrument"]]["adj_close"]
    cash = pit_daily(load_macro(engine, ["DFF"])["DFF"], spy.index).shift(1) / 100 / 252
    tables = overlay_tables(spy.pct_change(), prices["^VIX"]["close"], cash, preds, cfg, pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))
    bad = verify_against_record(md, cls, tables, risk)
    if bad:
        return None, "Recomputed tables differ from the frozen holdout record (" + ", ".join(bad) + "), so no rule-based holdout statements were made."
    return {"first": dates[0], "last": dates[1], "cls": cls, "overlay": {"performance": tables["performance"], "tests": tables["tests"]},
            "risk": risk}, None


def gather(engine, cfg: dict, repo: Path, skip_sensitivity: bool = False) -> ReportData:
    primary = float(cfg["target"]["threshold_quantile"])
    with engine.connect() as conn:
        cov = conn.execute(text("select min(trade_date), max(trade_date) from mkt.price_daily")).one()
        trials = pd.DataFrame(conn.execute(text(
            "select hyperparameters->>'model' as model, count(*) as fits, "
            "count(distinct hyperparameters->'params') as configs from ml.model_trial "
            "where coalesce(hyperparameters->>'purpose','walk_forward') = 'walk_forward' "
            "and hyperparameters->>'label' = :lab group by 1 order by 1"), {"lab": label_name(cfg)}).fetchall(),
            columns=["model", "fits", "configs"])
    manifest_path = repo / "freeze" / fz.MANIFEST_NAME
    results_path = repo / "freeze" / fz.RESULTS_NAME
    rd = ReportData(
        cfg=cfg, generated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        git_sha=(fz.git_state(repo) or {}).get("sha"),
        manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else None,
        holdout_md=results_path.read_text(encoding="utf-8") if results_path.exists() else None,
        dq=_dq(engine),
        n_configured_entities=len([t for g in cfg["data"]["tickers"].values() for t in g]) + len(cfg["data"]["fred_series"]),
        price_coverage=(str(cov[0]), str(cov[1])), trials=trials,
        feature_defs=FEATURE_DEFS, specs=fz.spec_summary(full_ladder(pd.Series(dtype=float))),
    )
    for q in [primary] + ([] if skip_sensitivity else [0.9]):
        block = _quantile_block(engine, cfg, q)
        if block is not None:
            rd.q[q] = block
    if not skip_sensitivity:
        rd.fixed = _fixed_block(engine, cfg)
    if primary in rd.q:
        rd.overlay = _overlay(engine, cfg, rd.q[primary]["preds"])
    rd.risk = _risk(engine, cfg)
    rd.analysis = _analysis(engine)
    rd.drift = _stored(engine, "drift_latest")
    rd.holdout, rd.holdout_note = _holdout(engine, cfg, repo, rd.holdout_md)
    return rd
