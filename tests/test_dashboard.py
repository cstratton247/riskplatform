import json

import numpy as np
import pandas as pd
import pytest
import requests

from riskplatform.dashboard import views
from riskplatform.dashboard.client import ApiClient, ApiError
from riskplatform.reporting.publish import build_payloads, to_jsonable
from test_reporting import _rd


class FakeResp:
    def __init__(self, status, body=None):
        self.status_code, self._body = status, body

    def json(self):
        if self._body is None:
            raise ValueError("no body")
        return self._body


class FakeSession:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc, self.calls = resp, exc, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params, timeout))
        if self.exc:
            raise self.exc
        return self.resp


# ------------------------------------------------------------------ client
def test_client_returns_json_and_handles_missing_and_errors():
    s = FakeSession(FakeResp(200, {"ok": 1}))
    c = ApiClient("http://api:8000/", session=s, timeout=3)
    assert c.get("/health", {"a": 1}) == {"ok": 1}
    assert s.calls[0] == ("http://api:8000/health", {"a": 1}, 3)
    assert ApiClient("http://x", session=FakeSession(FakeResp(404, {"detail": "none"}))).get("/p", allow_404=True) is None
    with pytest.raises(ApiError, match="404.*none"):
        ApiClient("http://x", session=FakeSession(FakeResp(404, {"detail": "none"}))).get("/p")
    with pytest.raises(ApiError, match="500"):
        ApiClient("http://x", session=FakeSession(FakeResp(500))).get("/p")
    with pytest.raises(ApiError, match="Cannot reach the API"):
        ApiClient("http://x", session=FakeSession(exc=requests.ConnectionError("boom"))).get("/p")


# ------------------------------------------------------------------ views fed by the REAL publisher output
def _payloads():
    rd = _rd()
    idx = pd.bdate_range("2013-01-04", periods=400)
    rd.overlay["returns"] = pd.DataFrame(
        {"buy_hold": np.random.default_rng(0).normal(0.0004, 0.01, 400),
         "model_random_forest": np.random.default_rng(1).normal(0.0004, 0.006, 400)}, index=idx)
    return {k: json.loads(json.dumps(to_jsonable(v), allow_nan=False)) for k, v in build_payloads(rd).items()}


def test_model_views_match_the_published_shapes():
    mc = _payloads()["model_comparison"]
    fm = views.fold_mean_df(mc, "0.80")
    assert fm.columns[0] == "model" and list(fm["pr_auc"]) == sorted(fm["pr_auc"], reverse=True)
    pf = views.per_fold_pr_auc_df(mc, "0.80")
    assert list(pf.index) == ["wf_2013", "wf_2014"] and "random_forest" in pf.columns
    assert len(views.tests_df(mc, "0.80")) == 3 and len(views.tests_df(mc, "0.80", garch=True)) == 1
    sc = views.scorecard_df(mc)
    assert sc.columns[0] == "hypothesis" and len(sc) == 4


def test_overlay_and_risk_views():
    p = _payloads()
    perf = views.overlay_performance_df(p["overlay"])
    assert perf.index.name == "strategy" and "model_random_forest" in perf.index
    cum = views.overlay_cumulative_df(p["overlay"])
    assert isinstance(cum.index, pd.DatetimeIndex) and cum.shape[1] == 2 and len(cum) < 400   # weekly, not daily
    assert (cum.iloc[0] > 0).all()
    risk = p["risk"]
    bt = views.backtest_df(risk)
    assert bt.set_index("method").loc["historical", "kupiec_rejects"] and not bt.set_index("method").loc["fhs_gjr_garch", "kupiec_rejects"]
    assert list(views.basel_df(risk).columns) == ["basel_green", "basel_yellow", "basel_red"]
    js = views.joint_shocks_df(risk)
    assert len(js) == 3 and "SPY -20%" in js.loc[0, "shocks"]


def test_signal_and_predictions_views():
    sig = {"as_of_date": "2026-10-09", "probability": 0.32, "base_rate_last_250": 0.2, "model": "random_forest",
           "trained_through": "2026-10-02", "n_train": 5000, "description": "d", "rv_5d": 0.1, "rv_21d": 0.12,
           "vix_level": 17.0, "threshold_vol": 0.14}
    v = views.signal_view(sig)
    assert v["probability_text"] == "32%" and np.isclose(v["delta_pp"], 12) and v["relative_text"] == "1.6x the recent base rate"
    assert v["context"]["VIX"] == 17.0
    pdf = views.predictions_df({"data": [{"as_of_date": "2020-03-16", "probability": 0.9, "outcome": 1, "fold": "wf_2020"},
                                         {"as_of_date": "2020-03-17", "probability": 0.8, "outcome": None, "fold": "wf_2020"}]})
    assert isinstance(pdf.index, pd.DatetimeIndex) and pdf["actual"].iloc[0] == 1.0 and np.isnan(pdf["actual"].iloc[1])
    assert views.predictions_df({"data": []}).empty
