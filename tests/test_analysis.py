import json

import numpy as np
import pandas as pd

from riskplatform.analysis.diagnostics import (
    calibration_fit,
    calibration_summary,
    regime_performance,
    reliability,
)
from riskplatform.analysis.importance import (
    importance_by_regime,
    permutation_deltas,
    regime_from_vix,
    row_log_loss,
    run_importance,
    summarize_coefficients,
    summarize_importance,
)
from riskplatform.analysis.run import compute_analysis, feature_groups
from riskplatform.features.compute import BASE_FEATURES
from riskplatform.features.labels import make_labels
from riskplatform.models.benchmarks import logit_model
from riskplatform.validation.walkforward import make_folds, run_walk_forward

MODELING_START, HOLDOUT = "2006-01-01", "2024-01-01"


def _frame(n=4800, seed=1):
    """Persistent-volatility data: backward vol features carry signal, the rest are pure noise."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    lv = np.zeros(n)
    for i in range(1, n):
        lv[i] = 0.97 * lv[i - 1] + rng.normal(0, 0.12)
    sigma = 0.008 * np.exp(lv)
    r = pd.Series(sigma * rng.normal(size=n), index=idx)
    f = pd.DataFrame(rng.normal(size=(n, len(BASE_FEATURES))), index=idx, columns=BASE_FEATURES)
    for w in (5, 21, 63):
        f[f"rv_{w}d"] = np.sqrt(252 * r.pow(2).rolling(w).mean())
    f["ret_1d"] = r
    f["vix_level"] = 100 * sigma * np.sqrt(252) * np.exp(rng.normal(0, 0.1, n))
    f["parkinson_21d"] = f["rv_21d"] * np.exp(rng.normal(0, 0.1, n))
    f["garman_klass_21d"] = f["rv_21d"] * np.exp(rng.normal(0, 0.1, n))
    return f.join(make_labels(r, 5, 0.80, 252)[["y", "label_known_date", "threshold", "rv_fwd"]])


# ---- permutation machinery ------------------------------------------------------------------

def test_permutation_flags_the_informative_column_and_not_the_noise_column():
    rng = np.random.default_rng(0)
    n = 4000
    X = rng.normal(size=(n, 2))
    y = (rng.random(n) < 1 / (1 + np.exp(-2.5 * X[:, 0]))).astype(int)
    predict = lambda A: 1 / (1 + np.exp(-2.5 * A[:, 0]))          # the true model
    d = permutation_deltas(predict, X, y, {"signal": [0], "noise": [1]}, 10, rng)
    assert d["signal"].mean() > 0.2
    assert d["noise"].mean() == 0.0                              # model ignores column 1 exactly
    assert d["signal"].shape == (n,)


def test_group_permutation_uses_one_shared_permutation():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.arange(50.0), np.arange(50.0) * 2])
    seen = []
    def predict(A):
        seen.append(A.copy())
        return np.full(len(A), 0.5)
    permutation_deltas(predict, X, np.zeros(50), {"g": [0, 1]}, 1, rng)
    permuted = seen[-1]
    assert np.allclose(permuted[:, 1], permuted[:, 0] * 2)       # columns moved together
    assert not np.allclose(permuted[:, 0], X[:, 0])


def test_row_log_loss_is_finite_at_the_extremes_and_matches_the_formula():
    assert np.isfinite(row_log_loss([1, 0], [0.0, 1.0])).all()
    assert np.isclose(row_log_loss([1], [0.8])[0], -np.log(0.8))


# ---- regimes --------------------------------------------------------------------------------

def test_regime_boundaries_and_missing_values():
    s = regime_from_vix(pd.Series([10.0, 15.0, 24.99, 25.0, 60.0, np.nan]), 15.0, 25.0)
    assert s.iloc[0] == "calm" and s.iloc[4] == "stressed"
    assert s.iloc[1] == "normal" and s.iloc[2] == "normal" and s.iloc[3] == "stressed"
    assert pd.isna(s.iloc[5])


def test_regime_thresholds_must_be_ordered():
    import pytest
    with pytest.raises(ValueError):
        regime_from_vix(pd.Series([10.0]), 25.0, 15.0)


# ---- calibration ----------------------------------------------------------------------------

def test_calibration_slope_is_one_for_calibrated_and_below_one_for_overconfident_forecasts():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.random(len(p)) < p).astype(int)
    good = calibration_fit(y, p)
    assert abs(good["slope"] - 1) < 0.08 and abs(good["intercept"]) < 0.08
    logit = np.log(p / (1 - p))
    over = 1 / (1 + np.exp(-2.5 * logit))                         # pushed toward 0 and 1
    assert calibration_fit(y, over)["slope"] < 0.6


def test_calibration_is_undefined_for_constant_forecasts_or_one_class():
    assert np.isnan(calibration_fit([0, 1, 0, 1], [0.3] * 4)["slope"])
    assert np.isnan(calibration_fit([0, 0, 0], [0.1, 0.5, 0.9])["slope"])


def _preds(n=1500, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2014-01-01", periods=n)
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"model": "m", "fold": "wf_2014", "as_of_date": idx, "prob": p, "y": y})


def test_calibration_summary_interval_contains_the_point_estimate():
    t = calibration_summary(_preds(), ["m"], draws=60, mean_block=20, seed=1).iloc[0]
    assert t["slope_lo"] <= t["slope"] <= t["slope_hi"] and t["n"] == 1500
    assert t["intercept_lo"] <= t["intercept"] <= t["intercept_hi"]


def test_reliability_counts_cover_every_row_and_regime_table_partitions_the_rows():
    preds = _preds()
    rel = reliability(preds, ["m"], bins=10)
    assert rel["n"].sum() == len(preds) and (rel["bin"] == range(1, len(rel) + 1)).all()
    vix = pd.Series(np.where(np.arange(len(preds)) % 3 == 0, 12.0, np.where(np.arange(len(preds)) % 3 == 1, 20.0, 30.0)),
                    index=preds["as_of_date"])
    reg = regime_performance(preds, regime_from_vix(vix, 15, 25), ["m"])
    assert set(reg["regime"]) == {"calm", "normal", "stressed"} and reg["n"].sum() == len(preds)


def test_regime_roc_auc_interval_covers_chance_for_noise_and_excludes_it_for_signal():
    rng = np.random.default_rng(9)
    n = 3000
    idx = pd.bdate_range("2012-01-01", periods=n)
    vix = pd.Series(np.where(np.arange(n) % 2 == 0, 12.0, 20.0), index=idx)     # calm / normal only
    y = (rng.random(n) < 0.3).astype(int)
    signal = np.clip(0.15 + 0.5 * y + rng.normal(0, 0.15, n), 0.01, 0.99)
    noise = rng.uniform(0.01, 0.99, n)
    preds = pd.concat([pd.DataFrame({"model": m, "fold": "f", "as_of_date": idx, "prob": p, "y": y})
                       for m, p in (("signal", signal), ("noise", noise))], ignore_index=True)
    t = regime_performance(preds, regime_from_vix(vix, 15, 25), ["signal", "noise"], draws=80, mean_block=10, seed=2)
    t = t.set_index(["model", "regime"])
    assert t.loc[("signal", "calm"), "roc_auc_lo"] > 0.7
    assert t.loc[("noise", "calm"), "roc_auc_lo"] < 0.5 < t.loc[("noise", "calm"), "roc_auc_hi"]
    assert (t["roc_auc_lo"] <= t["roc_auc"]).all() and (t["roc_auc"] <= t["roc_auc_hi"]).all()
    assert ("signal", "stressed") not in t.index                                 # empty regime is omitted, not faked


# ---- end to end -----------------------------------------------------------------------------

def _specs():
    return {"logit_full": logit_model("logit_full", "logistic", list(BASE_FEATURES))}


def test_importance_finds_the_proxy_group_and_gives_noise_groups_about_zero():
    # In this synthetic frame vix_level is a near-exact proxy for latent volatility, so the
    # implied_vol group must dominate; groups made of pure noise must sit near zero.
    frame = _frame()
    folds = make_folds(2015, 2017)
    regime = regime_from_vix(frame["vix_level"], 15, 25)
    res = run_importance(frame, _specs(), folds, list(BASE_FEATURES), MODELING_START, HOLDOUT,
                         feature_groups(), n_repeats=5, seed=0, regime=regime)
    g = summarize_importance(res["group_deltas"], "group").set_index("group")
    top = g["mean_delta"].idxmax()
    assert top == "implied_vol" and g.loc[top, "mean_delta"] > 0.1
    noise = g.loc[["cross_section", "rates", "volume", "macro"], "mean_delta"]
    assert (noise.abs() < g.loc[top, "mean_delta"] / 20).all()
    assert g.loc[top, "folds_positive"] == g.loc[top, "n_folds"] == 3
    coef = summarize_coefficients(res["coefficients"])
    assert set(coef["model"]) == {"logit_full"} and len(coef) == len(BASE_FEATURES)
    by_regime = importance_by_regime(res["group_deltas"])
    assert set(by_regime["regime"]) <= {"calm", "normal", "stressed"}


def test_importance_is_reproducible_for_a_fixed_seed():
    frame, folds = _frame(), make_folds(2016, 2016)
    kw = {"required_features": list(BASE_FEATURES), "modeling_start": MODELING_START, "holdout_start": HOLDOUT,
              "feature_groups": feature_groups(), "n_repeats": 3, "seed": 11}
    a = run_importance(frame, _specs(), folds, **kw)["features"]["delta"].to_numpy()
    b = run_importance(frame, _specs(), folds, **kw)["features"]["delta"].to_numpy()
    assert np.array_equal(a, b)


def test_holdout_rows_never_enter_the_analysis():
    frame, folds = _frame(), make_folds(2016, 2016)
    kw = {"required_features": list(BASE_FEATURES), "modeling_start": MODELING_START, "holdout_start": HOLDOUT,
              "feature_groups": feature_groups(), "n_repeats": 2, "seed": 0}
    base = run_importance(frame, _specs(), folds, **kw)["features"]["delta"].to_numpy()
    poisoned = frame.copy()
    late = poisoned.index >= pd.Timestamp(HOLDOUT)
    poisoned.loc[late, BASE_FEATURES] = 1e6
    assert np.array_equal(base, run_importance(poisoned, _specs(), folds, **kw)["features"]["delta"].to_numpy())


def test_compute_analysis_payload_is_json_and_has_every_section():
    frame = _frame()
    folds = make_folds(2016, 2017)
    cfg = {"analysis": {"importance_models": ["logit_full"], "permutation_repeats": 2, "seed": 0,
                        "regimes": {"calm_max": 15.0, "stressed_min": 25.0},
                        "calibration_bootstrap_draws": 20, "reliability_bins": 5},
           "validation": {"modeling_start": MODELING_START, "final_holdout_start": HOLDOUT},
           "stats": {"mean_block_length": 20}}
    wf = run_walk_forward(frame, _specs(), folds, list(BASE_FEATURES), MODELING_START, HOLDOUT)
    payload = compute_analysis(frame, wf.preds, cfg, _specs(), folds, "abc123")
    json.dumps(payload, allow_nan=False)                          # NaN/inf must have become null
    for k in ("feature_importance", "group_importance", "group_importance_by_fold", "group_importance_by_regime",
              "coefficients", "calibration", "reliability", "regime_performance", "disclosures"):
        assert payload[k], k
    assert payload["meta"]["git_sha"] == "abc123"
    g = payload["group_importance"][0]
    assert g["n_features"] >= 1 and abs(g["delta_per_feature"] * g["n_features"] - g["mean_delta"]) < 1e-9
    assert "roc_auc_lo" in payload["regime_performance"][0]
