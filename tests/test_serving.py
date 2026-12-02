import copy
import json

import numpy as np
import pandas as pd
import pytest

from riskplatform.api.cache import TTLCache
from riskplatform.features.compute import BASE_FEATURES
from riskplatform.reporting.publish import build_payloads, frame_to_records, to_jsonable
from riskplatform.serving.score import signal_payload, split_for_scoring
from test_reporting import _rd
from test_walkforward import MODELING_START, _frame


# ------------------------------------------------------------------ JSON conversion
def test_to_jsonable_handles_pandas_numpy_nan_and_dates():
    df = pd.DataFrame({("a", "x"): [1.5, np.nan], "d": pd.to_datetime(["2020-01-01", "2020-01-02"]),
                       "i": np.array([1, 2], dtype=np.int64)}, index=["r1", "r2"])
    obj = {"frame": df, "series": pd.Series({"k": np.float64(np.inf), "m": np.int64(3)}),
           "nested": [np.bool_(True), (np.nan, "s")], "ts": pd.Timestamp("2021-05-05")}
    out = to_jsonable(obj)
    json.dumps(out, allow_nan=False)                                   # strict JSON: no NaN / Infinity anywhere
    assert out["frame"][1]["a / x"] is None and out["frame"][0]["d"].startswith("2020-01-01")
    assert out["series"] == {"k": None, "m": 3} and out["nested"] == [True, [None, "s"]]
    assert frame_to_records(df, index=False)[0]["i"] == 1


def test_payloads_are_strict_json_and_contain_the_expected_documents():
    rd = _rd()
    payloads = build_payloads(rd)
    assert {"model_comparison", "overlay", "risk", "data_quality"} <= set(payloads) and "freeze" not in payloads
    for p in payloads.values():
        json.dumps(to_jsonable(p), allow_nan=False)
    mc = payloads["model_comparison"]
    assert set(mc["by_quantile"]) == {"0.80", "0.90"} and len(mc["scorecard"]) == 4
    assert mc["executive_summary"] and mc["findings"] and mc["meta"]["git_sha"] == "abcdef1234567"
    assert payloads["data_quality"]["n_failed"] == 1
    rd.manifest = {"freeze_id": "f" * 64, "git_sha": "abc", "created_utc": "now", "hypotheses": {"H1": "x"},
                   "holdout_start": "2024-01-01"}
    assert build_payloads(rd)["freeze"]["holdout_evaluated"] is False


# ------------------------------------------------------------------ scoring helpers
def test_scoring_trains_on_labeled_rows_and_scores_only_the_unlabeled_tail():
    frame = _frame()
    train, tail = split_for_scoring(frame, MODELING_START)
    assert train["y"].notna().all() and len(tail) == 5                  # the last 5 days have no label yet
    assert tail.index.min() > train.index.max() and set(tail.index).isdisjoint(train.index)
    assert tail[list(BASE_FEATURES)].notna().all().all()
    assert (train["label_known_date"] <= frame.index.max()).all()


def test_signal_payload_fields_and_wording():
    frame = _frame()
    train, tail = split_for_scoring(frame, MODELING_START)
    probs = pd.Series(np.linspace(0.2, 0.4, len(tail)), index=tail.index)
    cfg = copy.deepcopy(_rd().cfg)
    cfg["target"]["threshold_lookback_obs"] = 252
    p = signal_payload(model="random_forest", model_version_id=7, probs=probs, train=train, frame=frame,
                       chosen_params={"max_depth": 4}, cfg=cfg, git_sha="abc")
    assert p["as_of_date"] == tail.index.max().date().isoformat() and np.isclose(p["probability"], 0.4)
    assert p["trained_through"] == train.index.max().date().isoformat() and p["n_train"] == len(train)
    assert np.isclose(p["base_rate_last_250"], train["y"].astype(int).tail(250).mean())
    assert "next 5 trading days" in p["description"] and "80% quantile" in p["description"]
    assert len(p["recent"]) == 5 and p["model_version_id"] == 7
    json.dumps(p, allow_nan=False)


# ------------------------------------------------------------------ cache
def test_ttl_cache_hits_expires_and_separates_keys():
    now = [0.0]
    cache = TTLCache(ttl=30, clock=lambda: now[0])
    calls = []
    load = lambda k: (lambda: calls.append(k) or f"v{len(calls)}")
    assert cache.get_or_set("a", load("a")) == "v1" and cache.get_or_set("a", load("a")) == "v1"
    assert cache.get_or_set("b", load("b")) == "v2" and calls == ["a", "b"]
    now[0] = 29.9
    assert cache.get_or_set("a", load("a")) == "v1"                       # still fresh
    now[0] = 30.1
    assert cache.get_or_set("a", load("a")) == "v3"                       # expired -> recomputed
    cache.clear()
    assert cache.get_or_set("b", load("b")) == "v4"


# ------------------------------------------------------------------ HTTP layer (needs fastapi + httpx)
class FakeRepo:
    def __init__(self, signal=True):
        self._signal = signal

    def health(self):
        return {"status": "ok", "db": True}

    def latest_signal(self):
        return {"as_of_date": "2026-10-09", "probability": 0.31} if self._signal else None

    def models(self):
        return [{"name": "random_forest", "family": "random_forest", "purpose": "walk_forward", "versions": 11}]

    def predictions(self, model, purpose, start, end, limit, offset):
        return {"model": model, "purpose": purpose, "count": 1,
                "data": [{"as_of_date": "2020-03-16", "probability": 0.9, "outcome": 1, "fold": "wf_2020"}]}

    def latest_features(self):
        return {"as_of_date": "2026-10-09", "features": [{"name": "rv_5d", "group": "backward_vol", "value": 0.1}]}

    def results_index(self):
        return [{"key": "overlay", "created_at": "now", "git_sha": "abc"}]

    def result(self, key):
        return {"ok": True} if key == "overlay" else None


def _client(repo):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from riskplatform.api.main import create_app
    return TestClient(create_app(repo))


def test_api_routes_status_codes_and_headers():
    c = _client(FakeRepo())
    assert c.get("/health").json()["status"] == "ok"
    r = c.get("/v1/signal/latest")
    assert r.status_code == 200 and r.json()["probability"] == 0.31
    assert "x-process-time-ms" in r.headers and r.headers["cache-control"] == "public, max-age=30"
    assert "cache-control" not in c.get("/health").headers
    assert c.get("/v1/models").json()[0]["name"] == "random_forest"
    assert c.get("/v1/features/latest").json()["features"][0]["name"] == "rv_5d"
    assert c.get("/v1/results").json()[0]["key"] == "overlay"
    assert c.get("/v1/results/overlay").json() == {"ok": True}
    assert c.get("/v1/results/missing").status_code == 404


def test_api_validates_inputs_and_reports_a_missing_signal():
    c = _client(FakeRepo(signal=False))
    assert c.get("/v1/signal/latest").status_code == 404
    ok = c.get("/v1/predictions", params={"model": "random_forest", "start": "2020-01-01", "end": "2020-12-31"})
    assert ok.status_code == 200 and ok.json()["data"][0]["outcome"] == 1
    assert c.get("/v1/predictions", params={"model": "x; drop table"}).status_code == 422
    assert c.get("/v1/predictions", params={"model": "random_forest", "limit": 99999}).status_code == 422
    assert c.get("/v1/predictions", params={"model": "random_forest", "purpose": "other"}).status_code == 422
    assert c.get("/v1/predictions").status_code == 422
    assert c.get("/v1/results/Bad-Key!").status_code == 422
