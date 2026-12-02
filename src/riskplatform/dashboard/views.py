"""Pure functions that turn API payloads into display-ready tables (no Streamlit here)."""
from __future__ import annotations

import pandas as pd

ALPHA = 0.05


def signal_view(sig: dict) -> dict:
    p, base = float(sig["probability"]), float(sig["base_rate_last_250"])
    ratio = p / base if base > 0 else float("nan")
    return {
        "as_of": sig["as_of_date"], "probability_text": f"{p:.0%}", "base_text": f"{base:.0%}",
        "delta_pp": (p - base) * 100, "relative_text": f"{ratio:.1f}x the recent base rate" if base > 0 else "n/a",
        "model": sig["model"], "trained_through": sig["trained_through"], "n_train": sig["n_train"],
        "description": sig["description"], "caveat": sig.get("caveat", ""),
        "context": {"5-day realized vol": sig["rv_5d"], "21-day realized vol": sig["rv_21d"],
                    "VIX": sig["vix_level"], "threshold vol": sig.get("threshold_vol")},
    }


def _model_index(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={"index": "model"}) if "index" in df.columns else df


def fold_mean_df(payload: dict, quantile: str) -> pd.DataFrame:
    df = _model_index(pd.DataFrame(payload["by_quantile"][quantile]["fold_mean"]))
    return df.sort_values("pr_auc", ascending=False).reset_index(drop=True)


def per_fold_pr_auc_df(payload: dict, quantile: str) -> pd.DataFrame:
    """One row per test year. The published index column is named `scope` (or `index` if unnamed)."""
    df = pd.DataFrame(payload["by_quantile"][quantile]["per_fold_pr_auc"])
    key = "scope" if "scope" in df.columns else "index"
    return df.set_index(key).rename_axis("scope")


def tests_df(payload: dict, quantile: str, garch: bool = False) -> pd.DataFrame:
    rows = payload["by_quantile"][quantile].get("garch_tests" if garch else "tests")
    return pd.DataFrame(rows or [])


def scorecard_df(payload: dict) -> pd.DataFrame:
    return pd.DataFrame(payload["scorecard"]).rename(columns={"index": "hypothesis"})


def predictions_df(resp: dict) -> pd.DataFrame:
    df = pd.DataFrame(resp["data"])
    if df.empty:
        return pd.DataFrame(columns=["probability", "actual"])
    df["as_of_date"] = pd.to_datetime(df["as_of_date"])
    df["actual"] = df["outcome"].astype(float)
    return df.set_index("as_of_date")[["probability", "actual"]]


def overlay_performance_df(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame(payload["performance"]).rename(columns={"index": "strategy"})
    return df.set_index("strategy")


def overlay_cumulative_df(payload: dict) -> pd.DataFrame:
    rows = payload.get("cumulative")
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def backtest_df(risk: dict) -> pd.DataFrame:
    df = pd.DataFrame(risk["backtest"])
    df["kupiec_rejects"] = df["kupiec_p"] < ALPHA
    return df


def basel_df(risk: dict) -> pd.DataFrame:
    df = pd.DataFrame(risk["backtest"])
    df = df[df["conf"] == 0.99]
    return df.set_index("method")[["basel_green", "basel_yellow", "basel_red"]]


def joint_shocks_df(risk: dict) -> pd.DataFrame:
    rows = [{"scenario": k, "shocks": ", ".join(f"{a} {v:+.0%}" for a, v in d["shocks"].items()),
             "portfolio_return": d["portfolio_return"]} for k, d in risk["joint_shocks"].items()]
    rows.append({"scenario": "beta_scaled", "shocks": f"market {risk.get('beta_shock', float('nan')):+.1%} implied",
                 "portfolio_return": risk["beta_shock"]})
    return pd.DataFrame(rows)


def features_df(resp: dict) -> pd.DataFrame:
    return pd.DataFrame(resp["features"])
