"""Vendor revisions: how much did history change between two pulls?

Yahoo restates adjusted prices after dividends and splits, so an `adj_close` that differs from an earlier pull is
expected; what matters is that it is measured and visible, because returns and features are built from it.
Everything here is database-free; the CLI feeds it stored pulls.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

COLUMNS = ("close", "adj_close")


def revision_diff(old: pd.DataFrame, new: pd.DataFrame, column: str, tol: float) -> dict:
    """Compare one price column on the dates both frames share. Frames need `trade_date` (datetime) and `column`."""
    merged = old[["trade_date", column]].merge(new[["trade_date", column]], on="trade_date", suffixes=("_old", "_new"))
    merged = merged.dropna()
    if merged.empty:
        return {"compared": 0, "changed": 0, "max_rel": None, "first_changed": None, "sample": []}
    o, n = merged[f"{column}_old"].astype(float), merged[f"{column}_new"].astype(float)
    rel = ((n - o).abs() / o.abs().replace(0, np.nan)).fillna(0.0)
    hit = merged[rel > tol]
    return {"compared": len(merged), "changed": len(hit), "max_rel": float(rel.max()),
            "first_changed": None if hit.empty else hit["trade_date"].min().strftime("%Y-%m-%d"),
            "sample": hit["trade_date"].dt.strftime("%Y-%m-%d").head(10).tolist()}


def frame_from_payload(payload) -> pd.DataFrame:
    """A stored pull (JSON text or already-decoded records) as a frame with datetime `trade_date`."""
    records = json.loads(payload) if isinstance(payload, (str, bytes)) else payload
    df = pd.DataFrame(records)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def compare_pulls(old_payload, new_payload, tol: float) -> dict:
    old, new = frame_from_payload(old_payload), frame_from_payload(new_payload)
    return {c: revision_diff(old, new, c, tol) for c in COLUMNS} | {
        "rows_old": len(old), "rows_new": len(new)}


def summary_table(rows: list[dict]) -> pd.DataFrame:
    """One line per ticker from compare_pulls results augmented with ticker and pull metadata."""
    out = []
    for r in rows:
        out.append({"ticker": r["ticker"], "old_pull": r["old_fetched"], "new_pull": r["new_fetched"],
                    "identical": r["same_hash"], "compared": r["adj_close"]["compared"],
                    "close_changed": r["close"]["changed"], "close_max_rel": r["close"]["max_rel"],
                    "adj_changed": r["adj_close"]["changed"], "adj_max_rel": r["adj_close"]["max_rel"],
                    "adj_first_changed": r["adj_close"]["first_changed"]})
    return pd.DataFrame(out)
