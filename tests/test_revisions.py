import json

import numpy as np
import pandas as pd

from riskplatform.ingest.revisions import (
    compare_pulls,
    frame_from_payload,
    revision_diff,
    summary_table,
)


def _frame(n=10, adj_scale=1.0, close_scale=1.0, start="2020-01-01"):
    d = pd.bdate_range(start, periods=n)
    base = 100 + np.arange(n, dtype=float)
    return pd.DataFrame({"trade_date": d, "close": base * close_scale, "adj_close": base * adj_scale})


def _payload(df):
    return df.assign(trade_date=df["trade_date"].dt.strftime("%Y-%m-%d")).to_json(orient="records")


def test_identical_pulls_show_no_change():
    a = _frame()
    d = revision_diff(a, a.copy(), "adj_close", 1e-6)
    assert d["compared"] == 10 and d["changed"] == 0 and d["max_rel"] == 0.0 and d["first_changed"] is None


def test_dividend_style_restatement_changes_adjusted_close_but_not_close():
    old, new = _frame(), _frame(adj_scale=0.99)
    adj, close = revision_diff(old, new, "adj_close", 1e-6), revision_diff(old, new, "close", 1e-6)
    assert adj["changed"] == 10 and abs(adj["max_rel"] - 0.01) < 1e-12 and adj["first_changed"] == "2020-01-01"
    assert close["changed"] == 0                              # the old close-only check would have missed this


def test_tolerance_and_partial_overlap_and_no_overlap():
    old, new = _frame(), _frame(adj_scale=1 + 1e-9)
    assert revision_diff(old, new, "adj_close", 1e-6)["changed"] == 0         # below tolerance
    shifted = _frame(start="2020-01-08")
    d = revision_diff(old, shifted, "close", 1e-6)
    assert 0 < d["compared"] < 10                                              # only shared dates are compared
    none = revision_diff(old, _frame(start="2030-01-01"), "close", 1e-6)
    assert none["compared"] == 0 and none["max_rel"] is None
    json.dumps(none)                                                           # must be valid JSON for jsonb storage


def test_missing_values_are_ignored_and_details_are_json_safe():
    old, new = _frame(), _frame(adj_scale=1.02)
    new.loc[3, "adj_close"] = np.nan
    d = revision_diff(old, new, "adj_close", 1e-6)
    assert d["compared"] == 9 and d["changed"] == 9
    json.dumps(d)


def test_compare_pulls_accepts_json_text_and_decoded_records_and_builds_the_summary():
    old, new = _frame(), _frame(adj_scale=0.98)
    r = compare_pulls(_payload(old), json.loads(_payload(new)), 1e-6)
    assert r["rows_old"] == r["rows_new"] == 10 and r["adj_close"]["changed"] == 10 and r["close"]["changed"] == 0
    row = {"ticker": "SPY", "old_fetched": "a", "new_fetched": "b", "same_hash": False, **r}
    t = summary_table([row])
    assert list(t["ticker"]) == ["SPY"] and t.loc[0, "adj_changed"] == 10 and t.loc[0, "close_changed"] == 0
    assert frame_from_payload(_payload(old))["trade_date"].dtype.kind == "M"
