"""Out-of-sample permutation importance, standardized coefficients and regime grouping.

Permutation importance of a feature = mean increase in log loss on a fold's TEST rows when that
feature's column is shuffled across those rows (the fitted model is not refit). It is computed per
row, so the same permutations can be summarized overall or within any subset of days (regimes).

Limits that the report must state: correlated features share credit when permuted one at a time
(so each feature's delta understates its true value), which is why groups of related features are
permuted jointly as well; and a delta describes reliance of the fitted model, not causation.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from riskplatform.models.benchmarks import ModelSpec
from riskplatform.validation.walkforward import Fold, eligible_rows, split_fold

EPS = 1e-6
log = logging.getLogger(__name__)


def row_log_loss(y, p) -> np.ndarray:
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def permutation_deltas(predict, X: np.ndarray, y, columns: dict[str, list[int]],
                       n_repeats: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Per-row mean increase in log loss when each named column set is permuted.

    `columns` maps a name to the column indices permuted TOGETHER (one shared row permutation).
    Returns name -> array of length n_rows (average over repeats).
    """
    X = np.asarray(X, float)
    base = row_log_loss(y, predict(X))
    out = {}
    for name, idx in columns.items():
        acc = np.zeros(len(X))
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, idx] = X[rng.permutation(len(X))][:, idx]
            acc += row_log_loss(y, predict(Xp)) - base
        out[name] = acc / n_repeats
    return out


def regime_from_vix(vix: pd.Series, calm_max: float, stressed_min: float) -> pd.Series:
    """calm: VIX < calm_max; stressed: VIX >= stressed_min; normal otherwise. NaN stays NaN."""
    if calm_max >= stressed_min:
        raise ValueError("calm_max must be below stressed_min")
    v = pd.Series(vix, dtype=float)
    out = pd.Series(np.where(v < calm_max, "calm", np.where(v >= stressed_min, "stressed", "normal")),
                    index=v.index, dtype=object)
    out[v.isna()] = np.nan
    return out


def _coef_rows(spec: ModelSpec, model: str, fold: str) -> list[dict]:
    est = spec.last_fit.get("estimator")
    steps = getattr(est, "named_steps", None)
    if not steps or "logisticregression" not in steps:
        return []
    coefs = steps["logisticregression"].coef_.ravel()      # inputs are standardized: comparable
    return [{"model": model, "fold": fold, "feature": f, "coef": float(c)}
            for f, c in zip(spec.last_fit["features"], coefs)]


def run_importance(frame: pd.DataFrame, specs: dict[str, ModelSpec], folds: list[Fold],
                   required_features: list[str], modeling_start, holdout_start,
                   feature_groups: dict[str, list[str]], n_repeats: int, seed: int,
                   regime: pd.Series | None = None) -> dict[str, pd.DataFrame]:
    """Refit each model per walk-forward fold (same train/test rows as the evaluation), then
    permute test-fold columns. Returns row-level frames: features, group_deltas, coefficients."""
    rows = eligible_rows(frame, required_features, modeling_start, holdout_start)
    rng = np.random.default_rng(seed)
    feat_rows, group_rows, coef_rows = [], [], []
    t0 = time.perf_counter()
    for fold in folds:
        train, test = split_fold(rows, fold)
        if train.empty or test.empty:
            continue
        for name, spec in specs.items():
            spec.fit_predict(train, test)
            lf = spec.last_fit
            if not lf:
                continue                                        # e.g. prevalence: nothing to permute
            feats = lf["features"]
            est, make_x = lf["estimator"], lf["X"]
            X = np.asarray(make_x(test), float)
            y = test["y"].to_numpy()
            single = {f: [i] for i, f in enumerate(feats)}
            groups = {}
            for g, members in feature_groups.items():
                idx = [feats.index(m) for m in members if m in feats]
                if idx:
                    groups[g] = idx
            predict = lambda A, est=est: est.predict_proba(A)[:, 1]   # noqa: E731
            for kind, cols, sink in (("feature", single, feat_rows), ("group", groups, group_rows)):
                for key, d in permutation_deltas(predict, X, y, cols, n_repeats, rng).items():
                    sink.append(pd.DataFrame({
                        "model": name, "fold": fold.label, "as_of_date": test.index, kind: key, "delta": d,
                        "regime": (regime.reindex(test.index).to_numpy() if regime is not None else np.nan)}))
            coef_rows += _coef_rows(spec, name, fold.label)
            log.info("importance: %s %s done (%.0fs elapsed)", fold.label, name, time.perf_counter() - t0)
    empty = pd.DataFrame(columns=["model", "fold", "as_of_date", "delta", "regime"])
    return {
        "features": pd.concat(feat_rows, ignore_index=True) if feat_rows else empty.assign(feature=None),
        "group_deltas": pd.concat(group_rows, ignore_index=True) if group_rows else empty.assign(group=None),
        "coefficients": pd.DataFrame(coef_rows, columns=["model", "fold", "feature", "coef"]),
    }


def _per_fold(df: pd.DataFrame, key: str) -> pd.DataFrame:
    return df.groupby(["model", key, "fold"], sort=False)["delta"].mean().reset_index()


def summarize_importance(df: pd.DataFrame, key: str = "feature") -> pd.DataFrame:
    """Per (model, key): fold-mean delta, spread across folds, and how many folds were positive."""
    if df.empty:
        return pd.DataFrame(columns=["model", key, "mean_delta", "sd_across_folds", "folds_positive", "n_folds"])
    pf = _per_fold(df, key)
    g = pf.groupby(["model", key], sort=False)["delta"]
    out = pd.DataFrame({"mean_delta": g.mean(), "sd_across_folds": g.std(ddof=1),
                        "folds_positive": g.apply(lambda s: int((s > 0).sum())), "n_folds": g.size()}).reset_index()
    return out.sort_values(["model", "mean_delta"], ascending=[True, False]).reset_index(drop=True)


def fold_group_importance(df: pd.DataFrame) -> pd.DataFrame:
    """Group delta by model and fold: the stability view (does the ranking persist across years?)."""
    return _per_fold(df, "group").pivot_table(index=["model", "fold"], columns="group", values="delta").reset_index()


def summarize_coefficients(df: pd.DataFrame) -> pd.DataFrame:
    """Standardized logistic coefficients: fold mean and the share of folds with the modal sign."""
    if df.empty:
        return pd.DataFrame(columns=["model", "feature", "mean_coef", "sd_across_folds", "sign_consistency"])
    g = df.groupby(["model", "feature"], sort=False)["coef"]
    out = pd.DataFrame({"mean_coef": g.mean(), "sd_across_folds": g.std(ddof=1),
                        "sign_consistency": g.apply(lambda s: float(max((s > 0).mean(), (s < 0).mean())))}).reset_index()
    out["abs"] = out["mean_coef"].abs()
    return out.sort_values(["model", "abs"], ascending=[True, False]).drop(columns="abs").reset_index(drop=True)


def importance_by_regime(df: pd.DataFrame, key: str = "group") -> pd.DataFrame:
    """Mean delta (log-loss increase) within each VIX regime, per model and feature/group."""
    d = df.dropna(subset=["regime"])
    if d.empty:
        return pd.DataFrame(columns=["model", key, "regime", "mean_delta", "n_days"])
    g = d.groupby(["model", key, "regime"], sort=False)["delta"]
    return pd.DataFrame({"mean_delta": g.mean(), "n_days": g.size()}).reset_index()
