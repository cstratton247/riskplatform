"""Calibration and regime diagnostics computed from stored out-of-sample predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from riskplatform.validation.metrics import calibration_table, classification_metrics
from riskplatform.validation.stats import stationary_bootstrap_indices


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_fit(y, p) -> dict:
    """Logistic recalibration y ~ a + b * logit(p). Perfect calibration is slope 1, intercept 0;
    slope < 1 means forecasts are too extreme (overconfident), > 1 too timid. NaN if undefined."""
    y = np.asarray(y).astype(int)
    z = _logit(p)
    if y.min() == y.max() or np.ptp(z) < 1e-9:
        return {"slope": np.nan, "intercept": np.nan}
    m = LogisticRegression(C=1e10, max_iter=1000).fit(z.reshape(-1, 1), y)
    return {"slope": float(m.coef_[0, 0]), "intercept": float(m.intercept_[0])}


def calibration_summary(preds: pd.DataFrame, models: list[str], draws: int, mean_block: float,
                        seed: int) -> pd.DataFrame:
    """Pooled calibration slope/intercept per model with 95% stationary-block-bootstrap intervals
    (blocks, because overlapping 5-day labels make daily rows dependent)."""
    rng = np.random.default_rng(seed)
    out = []
    for m in models:
        g = preds[preds["model"] == m].sort_values("as_of_date")
        if g.empty:
            continue
        y, p = g["y"].to_numpy(), g["prob"].to_numpy()
        point = calibration_fit(y, p)
        s, i = [], []
        for _ in range(draws):
            idx = stationary_bootstrap_indices(len(y), mean_block, rng)
            f = calibration_fit(y[idx], p[idx])
            s.append(f["slope"]); i.append(f["intercept"])
        s, i = np.array(s, float), np.array(i, float)
        q = lambda a, qq: float(np.nanquantile(a, qq)) if np.isfinite(a).any() else np.nan   # noqa: E731
        out.append({"model": m, **point, "slope_lo": q(s, .025), "slope_hi": q(s, .975),
                    "intercept_lo": q(i, .025), "intercept_hi": q(i, .975), "n": len(y)})
    return pd.DataFrame(out)


def reliability(preds: pd.DataFrame, models: list[str], bins: int = 10) -> pd.DataFrame:
    """Equal-frequency reliability points (mean forecast vs observed frequency) per model."""
    out = []
    for m in models:
        g = preds[preds["model"] == m]
        if g.empty:
            continue
        t = calibration_table(g["y"], g["prob"], bins).reset_index(drop=True)
        t.insert(0, "model", m)
        t.insert(1, "bin", range(1, len(t) + 1))
        out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["model", "bin", "mean_pred", "frac_pos", "n"])


def _regime_auc_intervals(preds: pd.DataFrame, regime: pd.Series, m: str, draws: int,
                          mean_block: float, rng: np.random.Generator) -> dict:
    """95% block-bootstrap intervals for within-regime ROC-AUC. The WHOLE dated series is resampled in
    blocks and the regime is applied afterwards, so the time dependence is kept intact."""
    g = preds[preds["model"] == m].sort_values("as_of_date")
    y, p = g["y"].to_numpy(), g["prob"].to_numpy()
    reg = g["as_of_date"].map(regime).to_numpy(dtype=object)
    vals: dict = {}
    for _ in range(draws):
        idx = stationary_bootstrap_indices(len(y), mean_block, rng)
        yb, pb, rb = y[idx], p[idx], reg[idx]
        for name in ("calm", "normal", "stressed"):
            mk = rb == name
            if mk.sum() > 1 and yb[mk].min() != yb[mk].max():
                vals.setdefault(name, []).append(roc_auc_score(yb[mk], pb[mk]))
    return {k: (float(np.quantile(v, .025)), float(np.quantile(v, .975))) for k, v in vals.items()}


def regime_performance(preds: pd.DataFrame, regime: pd.Series, models: list[str], draws: int = 0,
                       mean_block: float = 20, seed: int = 0) -> pd.DataFrame:
    """Out-of-sample metrics within each VIX regime. PR-AUC is not comparable across regimes
    (base rates differ), so prevalence and mean forecast are reported beside it. With draws > 0,
    adds a 95% block-bootstrap interval for the within-regime ROC-AUC (roc_auc_lo / roc_auc_hi)."""
    rng = np.random.default_rng(seed)
    r = preds.assign(regime=preds["as_of_date"].map(regime))
    out = []
    for m in models:
        ci = _regime_auc_intervals(preds, regime, m, draws, mean_block, rng) if draws else {}
        for name, g in r[r["model"] == m].groupby("regime", sort=False):
            if pd.isna(name):
                continue
            met = classification_metrics(g["y"], g["prob"])
            row = {"model": m, "regime": name, "n": met["n"], "prevalence": met["prevalence"],
                   "mean_forecast": float(g["prob"].mean()), "pr_auc": met["pr_auc"],
                   "roc_auc": met["roc_auc"], "log_loss": met["log_loss"], "brier": met["brier"]}
            if draws:
                row["roc_auc_lo"], row["roc_auc_hi"] = ci.get(name, (np.nan, np.nan))
            out.append(row)
    return pd.DataFrame(out)
