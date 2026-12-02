"""Database integration tests: real PostgreSQL, real migrations, the project's own I/O code.

Skipped unless RISKPLATFORM_TEST_DATABASE_URL points at a server where the user may create databases,
e.g. postgresql+psycopg://risk:PASSWORD@localhost:5433/riskplatform. Each run creates a scratch
database, migrates it, and drops it afterward, so your real data is never touched.
"""
import atexit
import os
import uuid
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

URL = os.environ.get("RISKPLATFORM_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set RISKPLATFORM_TEST_DATABASE_URL to run database integration tests")
MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"
OPEN_END = date(9999, 12, 31)
_STATE = {}


def _engine():
    if "engine" in _STATE:
        return _STATE["engine"]
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    from riskplatform.migrate import migrate

    base = make_url(URL)
    name = f"rp_test_{uuid.uuid4().hex[:8]}"
    admin = create_engine(base, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'create database "{name}"'))
    engine = create_engine(base.set(database=name))
    result = migrate(engine, MIGRATIONS)
    assert not result["problems"], result

    def cleanup():
        engine.dispose()
        with admin.connect() as conn:
            conn.execute(text(f'drop database if exists "{name}" with (force)'))
        admin.dispose()

    atexit.register(cleanup)
    _STATE["engine"] = engine
    return engine


# ----------------------------------------------------------------------------- synthetic market
def _monthly_rows(rng, level, start="2011-01-01", end="2020-01-01", first_lag=35, revise_lag=120):
    rows = []
    for i, m in enumerate(pd.date_range(start, end, freq="MS")):
        v = level + i * 0.05 + rng.normal(0, 0.05)
        first, revised = m.date() + timedelta(days=first_lag), m.date() + timedelta(days=revise_lag)
        rows.append({"observation_date": m.date(), "valid_from": first, "valid_to": revised - timedelta(days=1), "value": float(v)})
        rows.append({"observation_date": m.date(), "valid_from": revised, "valid_to": OPEN_END, "value": float(v + rng.normal(0, 0.03))})
    return rows


def _seed_market(engine, n=2000, seed=0):
    from sqlalchemy import text

    from riskplatform.features.compute import PRICE_TICKERS
    from riskplatform.ingest.fred import apply_rule_lag

    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n)
    lv = np.zeros(n)
    for i in range(1, n):
        lv[i] = 0.97 * lv[i - 1] + rng.normal(0, 0.12)
    sigma = 0.008 * np.exp(lv)
    with engine.begin() as conn:
        conn.execute(text("insert into ref.trading_day (trade_date) values (:d) on conflict do nothing"),
                     [{"d": d.date()} for d in idx])
        ids = {r[0]: r[1] for r in conn.execute(text("select ticker, asset_id from ref.asset"))}
        src = conn.execute(text("select source_id from ref.data_source where name = 'yahoo_finance'")).scalar_one()
        for t in PRICE_TICKERS:
            if t == "^VIX":
                close = 100 * sigma * np.sqrt(252) * np.exp(rng.normal(0, 0.1, n))
            elif t == "^GSPC":
                close = 1000 * np.exp(np.cumsum(sigma * rng.standard_normal(n)))
            else:
                close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
            opn = close * (1 + rng.normal(0, 0.002, n))
            high, low = np.maximum(opn, close) * 1.004, np.minimum(opn, close) * 0.996
            vol = np.zeros(n, int) if t == "^VIX" else rng.integers(1_000_000, 5_000_000, n)
            conn.execute(
                text("insert into mkt.price_daily (asset_id, trade_date, open, high, low, close, adj_close, volume, source_id) "
                     "values (:a, :d, :o, :h, :l, :c, :c, :v, :s)"),
                [{"a": ids[t], "d": d.date(), "o": float(o), "h": float(h), "l": float(lo), "c": float(c), "v": int(v), "s": src}
                 for d, o, h, lo, c, v in zip(idx, opn, high, low, close, vol)])
        insert = text("insert into macro.observation_vintage (series_id, observation_date, valid_from, valid_to, value) "
                      "values (:s, :o, :vf, :vt, :v)")
        for sid, level, vol_ in (("DFF", 1.0, 0.01), ("DGS10", 3.0, 0.02), ("DGS2", 2.0, 0.02), ("T10Y2Y", 1.0, 0.01)):
            vals = level + np.cumsum(rng.normal(0, vol_, n))
            rows = apply_rule_lag([{"observation_date": d.date(), "valid_from": d.date(), "valid_to": OPEN_END, "value": float(v)}
                                   for d, v in zip(idx, vals)])
            conn.execute(insert, [{"s": sid, "o": r["observation_date"], "vf": r["valid_from"], "vt": r["valid_to"], "v": r["value"]} for r in rows])
        for sid, level in (("UNRATE", 5.0), ("CPIAUCSL", 250.0)):
            conn.execute(insert, [{"s": sid, "o": r["observation_date"], "vf": r["valid_from"], "vt": r["valid_to"], "v": r["value"]}
                                  for r in _monthly_rows(rng, level)])
    return idx


def _cfg():
    return {
        "target": {"asset": "^GSPC", "horizon_days": 5, "threshold_quantile": 0.8,
                   "threshold_lookback_obs": 252, "trading_days_per_year": 252},
        "validation": {"modeling_start": "2013-06-03", "test_years": [2016, 2017], "final_holdout_start": "2018-06-01"},
        "overlay": {"primary_model": "logit_tuned", "secondary_model": "hist_gb"},
        "stats": {"bootstrap_draws": 50, "mean_block_length": 10, "dm_horizon": 5, "seed": 1},
    }


def _pipeline():
    """Seed -> features -> labels -> modeling frame, once per test session."""
    if "pipe" in _STATE:
        return _STATE["pipe"]
    from riskplatform.features.compute import compute_features
    from riskplatform.features.store import (
        build_and_write_labels,
        load_feature_inputs,
        start_run,
        write_features,
    )
    from riskplatform.validation.store import load_modeling_frame

    engine, cfg = _engine(), _cfg()
    _seed_market(engine)
    feats = compute_features(load_feature_inputs(engine))
    run_id = start_run(engine, "integration_test")
    write_features(engine, feats, cfg["target"]["asset"], run_id)
    build_and_write_labels(engine, cfg)
    _STATE["pipe"] = {"engine": engine, "cfg": cfg, "feats": feats, "frame": load_modeling_frame(engine, cfg), "run_id": run_id}
    return _STATE["pipe"]


def _walk_forward():
    """Run the ladder over two folds and store everything, once per test session."""
    if "wf" in _STATE:
        return _STATE["wf"]
    from riskplatform.features.compute import BASE_FEATURES
    from riskplatform.features.store import start_run
    from riskplatform.models.benchmarks import default_ladder
    from riskplatform.models.garch import garch_logit
    from riskplatform.validation.store import frame_hash, write_walk_forward
    from riskplatform.validation.walkforward import evaluate, make_folds, run_walk_forward

    p = _pipeline()
    engine, cfg, frame = p["engine"], p["cfg"], p["frame"]
    specs = default_ladder()
    specs["garch_logit"] = garch_logit(frame["ret_1d"])
    v = cfg["validation"]
    res = run_walk_forward(frame, specs, make_folds(*v["test_years"]), list(BASE_FEATURES), v["modeling_start"], v["final_holdout_start"])
    metrics = evaluate(res.preds)
    run_id = start_run(engine, "integration_wf")
    write = lambda: write_walk_forward(engine, cfg, specs, res.preds, metrics, res.fold_info, res.trials, frame_hash(frame), run_id)
    write()
    _STATE["wf"] = {"specs": specs, "res": res, "metrics": metrics, "write": write}
    return _STATE["wf"]


# ----------------------------------------------------------------------------- tests
def test_migrations_apply_once_and_the_database_enforces_its_constraints():
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    from riskplatform.migrate import discover, migrate

    engine = _engine()
    again = migrate(engine, MIGRATIONS)
    assert again["applied"] == [] and not again["problems"]
    with engine.connect() as conn:
        recorded = [r[0] for r in conn.execute(text("select name from ops.schema_migration order by name"))]
    assert recorded == [m.name for m in discover(MIGRATIONS)]

    with engine.begin() as conn:                                          # finite-values CHECK (migration 003)
        conn.execute(text("insert into ref.trading_day (trade_date) values ('2000-01-03') on conflict do nothing"))
        fid = conn.execute(text("insert into feat.feature_definition (name, version, feature_group, description) "
                                "values ('it_probe', 1, 'x', 'x') returning feature_id")).scalar_one()
        aid = conn.execute(text("select asset_id from ref.asset where ticker = 'SPY'")).scalar_one()
    with pytest.raises(DBAPIError), engine.begin() as conn:
            conn.execute(text("insert into feat.feature_value (asset_id, as_of_date, feature_id, value) "
                              "values (:a, '2000-01-03', :f, 'NaN'::float8)"), {"a": aid, "f": fid})
    with engine.begin() as conn:
        conn.execute(text("delete from feat.feature_definition where name = 'it_probe'"))

    with pytest.raises(DBAPIError), engine.begin() as conn:                                        # overlapping vintages are impossible
            ins = text("insert into macro.observation_vintage (series_id, observation_date, valid_from, valid_to, value) "
                       "values ('UNRATE', '1999-01-01', :a, :b, 1.0)")
            conn.execute(ins, {"a": date(2000, 1, 1), "b": date(2000, 2, 1)})
            conn.execute(ins, {"a": date(2000, 1, 15), "b": date(2000, 3, 1)})
    with engine.begin() as conn:
        conn.execute(text("delete from macro.observation_vintage where observation_date = '1999-01-01'"))


def test_sql_point_in_time_function_agrees_with_the_python_lookup():
    from sqlalchemy import text

    from riskplatform.features.pit import pit_monthly

    engine = _engine()
    rng = np.random.default_rng(5)
    rows = _monthly_rows(rng, 5.0, "2013-01-01", "2016-12-01")
    with engine.begin() as conn:
        src = conn.execute(text("select source_id from ref.data_source where name = 'alfred'")).scalar_one()
        conn.execute(text("insert into macro.series (series_id, title, frequency, source_id, availability_method) "
                          "values ('IT_TEST', 'test', 'monthly', :s, 'alfred_vintage')"), {"s": src})
        conn.execute(text("insert into macro.observation_vintage (series_id, observation_date, valid_from, valid_to, value) "
                          "values ('IT_TEST', :o, :vf, :vt, :v)"),
                     [{"o": r["observation_date"], "vf": r["valid_from"], "vt": r["valid_to"], "v": r["value"]} for r in rows])
    dates = pd.date_range("2013-01-15", "2017-01-15", freq="9D")
    py = pit_monthly(pd.DataFrame(rows), pd.DatetimeIndex(dates), 1)["latest"]
    with engine.connect() as conn:
        for d, expected in zip(dates, py):
            got = conn.execute(text("select value from macro.latest_known_as_of('IT_TEST', :d)"), {"d": d.date()}).fetchall()
            if np.isnan(expected):
                assert got == [], d
            else:
                assert np.isclose(float(got[0][0]), expected), d


def test_features_labels_and_predictions_survive_a_database_round_trip():
    from sqlalchemy import text

    from riskplatform.validation.store import load_predictions

    p = _pipeline()
    engine, cfg, frame, feats = p["engine"], p["cfg"], p["frame"], p["feats"]
    for c in ("ret_1d", "rv_21d", "vix_level", "cpi_yoy", "sector_avgcorr_21d"):
        a, b = frame[c].astype(float), feats[c].reindex(frame.index)
        assert (a.notna() == b.notna()).all(), c                           # missing stays missing, never NaN-valued
        m = a.notna()
        assert m.sum() > 500 and np.allclose(a[m], b[m], atol=1e-9), c
    y = frame["y"].dropna().astype(int)
    assert y.isin([0, 1]).all() and 0.05 < y.mean() < 0.5 and frame["y"].isna().tail(5).all()

    wf = _walk_forward()
    res, specs = wf["res"], wf["specs"]
    wf["write"]()                                                          # a second write must replace, not duplicate
    loaded = load_predictions(engine, cfg)
    assert len(loaded) == len(res.preds)
    merged = loaded.merge(res.preds, on=["model", "fold", "as_of_date"], suffixes=("_db", "_mem"))
    assert len(merged) == len(res.preds) and np.allclose(merged["prob_db"], merged["prob_mem"]) and (merged["y_db"] == merged["y_mem"]).all()
    with engine.connect() as conn:
        pooled = conn.execute(text("select count(*) from ml.evaluation_result e join ml.model_version m using (model_version_id) "
                                   "where m.fold_label = 'pooled' and m.purpose = 'walk_forward' and e.metric_name = 'pr_auc'")).scalar_one()
    assert pooled == len(specs)


def test_published_results_are_served_by_the_repo():
    from datetime import date as d

    from riskplatform.api.service import Repo
    from riskplatform.reporting.publish import publish_results
    from test_reporting import _rd

    p = _pipeline()
    _walk_forward()                                                        # predictions must exist
    engine, cfg, frame = p["engine"], p["cfg"], p["frame"]
    keys = publish_results(engine, _rd())
    repo = Repo(engine, cfg, ttl=0)
    assert {"overlay", "risk", "model_comparison", "data_quality"} <= set(keys)
    assert repo.result("overlay")["window"] == ["2013-01-04", "2023-12-29"] and repo.result("nonexistent") is None
    assert set(keys) <= {r["key"] for r in repo.results_index()}
    health = repo.health()
    assert health["status"] == "ok" and health["published_results"] >= 4 and health["latest_price_date"]
    page = repo.predictions("har_logit", "walk_forward", None, None, 10, 0)
    assert page["count"] == 10 and all(r["outcome"] in (0, 1) for r in page["data"])
    ranged = repo.predictions("har_logit", "walk_forward", d(2016, 6, 1), d(2016, 6, 30), 100, 0)
    assert 0 < ranged["count"] <= 23 and all("2016-06-01" <= r["as_of_date"] <= "2016-06-30" for r in ranged["data"])
    feats = repo.latest_features()
    assert feats["as_of_date"] == frame.index.max().date().isoformat() and len(feats["features"]) >= 20


def test_production_scoring_keeps_exactly_one_champion():
    from sqlalchemy import text

    from riskplatform.serving.score import run_score

    p = _pipeline()
    engine, cfg, frame = p["engine"], p["cfg"], p["frame"]
    first = run_score(engine, cfg, Path("."), force=True)
    assert first["as_of_date"] == frame.index.max().date().isoformat() and 0 <= first["probability"] <= 1
    second = run_score(engine, cfg, Path("."), force=True)
    assert second["model_version_id"] != first["model_version_id"]
    with engine.connect() as conn:
        champions = conn.execute(text("select count(*) from ml.model_version where purpose = 'production' and status = 'champion'")).scalar_one()
        retired = conn.execute(text("select count(*) from ml.model_version where purpose = 'production' and status = 'retired'")).scalar_one()
        preds = conn.execute(text("select count(*) from ml.prediction p join ml.model_version m using (model_version_id) "
                                  "where m.purpose = 'production'")).scalar_one()
        stored = conn.execute(text("select payload->>'model_version_id' from serve.result where key = 'signal_latest'")).scalar_one()
    assert champions == 1 and retired == 1 and preds == 10 and int(stored) == second["model_version_id"]


def test_store_result_upserts_and_serializes_nan_as_null():
    from sqlalchemy import text

    from riskplatform.reporting.publish import store_result

    engine = _engine()
    store_result(engine, "analysis_test", {"a": 1.0, "bad": float("nan"), "frame": pd.DataFrame({"x": [1, 2]})}, "sha1")
    store_result(engine, "analysis_test", {"a": 2.0}, "sha2")
    with engine.connect() as conn:
        rows = conn.execute(text("select payload, git_sha from serve.result where key = 'analysis_test'")).fetchall()
    assert len(rows) == 1 and rows[0][0] == {"a": 2.0} and rows[0][1] == "sha2"
    store_result(engine, "analysis_test2", {"bad": float("nan"), "frame": pd.DataFrame({"x": [1, 2]})}, None)
    with engine.connect() as conn:
        payload = conn.execute(text("select payload from serve.result where key = 'analysis_test2'")).scalar_one()
    assert payload["bad"] is None and payload["frame"] == [{"index": 0, "x": 1}, {"index": 1, "x": 2}]
