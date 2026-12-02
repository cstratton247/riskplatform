import numpy as np
import pandas as pd

from riskplatform.monitoring.drift import Binner, feature_drift, fold_drift, ks_distance, monitor_summary, null_ks, psi
from riskplatform.validation.walkforward import make_folds, split_fold


def _ar(n, seed, phi=0.97):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    return x


def test_psi_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=20000)
    assert psi(ref, rng.normal(size=5000)) < 0.01
    assert psi(ref, rng.normal(loc=1.5, size=5000)) > 0.5
    assert psi(ref, rng.normal(scale=3.0, size=5000)) > 0.3          # variance change is also caught


def test_psi_matches_a_hand_computed_value():
    ref = np.arange(1000.0)                                           # 10 equal bins of 10%
    cur = np.concatenate([np.full(50, 5.0), np.arange(450.0, 1000.0, 1.0)[:50]])   # 50% bin 1, 50% bin 5
    b = Binner(ref, 10)
    # empty bins are floored at 1e-4 and the proportions renormalized to sum to 1
    s = 1 + 8 * EPS_FLOOR
    big, small = 0.5 / s, EPS_FLOOR / s
    ref_p = 0.1                                                        # ten equal reference bins
    expected = 2 * (big - ref_p) * np.log(big / ref_p) + 8 * (small - ref_p) * np.log(small / ref_p)
    assert abs(b.psi(cur) - expected) < 1e-9


EPS_FLOOR = 1e-4


def test_psi_is_invariant_to_monotone_transforms():
    rng = np.random.default_rng(1)
    ref = np.exp(rng.normal(size=4000))
    cur = np.exp(rng.normal(loc=0.4, size=300))
    assert abs(psi(ref, cur) - psi(np.log(ref), np.log(cur))) < 1e-12


def test_ks_null_threshold_is_bounded_and_not_degenerate_even_for_persistent_series():
    ref = _ar(4000, 3, phi=0.995)                                     # very persistent, like cpi_yoy
    null = null_ks(ref, 126, 200, np.random.default_rng(0))
    assert null.max() <= 1.0 and np.quantile(null, 0.95) < 0.99        # PSI v1 hit its cap here; KS cannot
    assert np.quantile(null, 0.95) > np.quantile(null, 0.5)
    assert abs(ks_distance(ref, ref)) < 1e-12


def test_psi_cap_is_what_made_version_one_blind():
    ref = np.arange(1000.0)
    one_bin_window = np.full(126, 50.0)
    assert 8.0 < psi(ref, one_bin_window) < 8.5                       # the ceiling observed on real data (8.28-8.31)


def test_flags_shifted_features_and_mostly_not_unchanged_ones():
    rng = np.random.default_rng(5)
    n_ref, n_cur = 3000, 126
    feats = [f"f{i}" for i in range(20)]
    ref = pd.DataFrame({f: _ar(n_ref, i) for i, f in enumerate(feats)})
    cur = pd.DataFrame({f: _ar(n_ref + n_cur, i)[n_ref:] for i, f in enumerate(feats)})   # same process, continued
    for f in feats[:5]:
        cur[f] = cur[f] + 6.0 * ref[f].std()                          # five features shifted by 6 sd
    d = feature_drift(ref, cur, feats, draws=200, seed=1).set_index("feature")
    assert d.loc[feats[:5], "flagged"].all() and d.loc[feats[:5], "out_of_range"].all()
    assert d.loc[feats[5:], "flagged"].mean() <= 0.35                 # chance flags only (nominal ~5%, autocorrelated)
    assert (d.loc[feats[:5], "mean_shift_sd"] > 3).all()
    assert d["detects_shift"].mean() > 0.6                            # most features would catch a 2-sd shift


def test_constant_nan_and_short_inputs_do_not_crash():
    ref = pd.DataFrame({"a": np.ones(500), "b": np.r_[np.nan, np.random.default_rng(0).normal(size=499)]})
    cur = pd.DataFrame({"a": np.ones(50), "b": [np.nan] * 50})
    d = feature_drift(ref, cur, ["a", "b"], draws=20, seed=0).set_index("feature")
    assert d.loc["a", "ks"] == 0.0 and not d.loc["a", "flagged"] and not d.loc["a", "detects_shift"]   # constant: blind, honestly
    assert np.isnan(d.loc["b", "psi"]) and not d.loc["b", "flagged"]    # too few values: unknown, not an alarm


def test_deterministic_for_a_fixed_seed():
    ref = pd.DataFrame({"a": _ar(2000, 1)})
    cur = pd.DataFrame({"a": _ar(2126, 1)[2000:] + 1})
    a = feature_drift(ref, cur, ["a"], draws=100, seed=3)
    b = feature_drift(ref, cur, ["a"], draws=100, seed=3)
    assert a.equals(b)


def _frame(shift_year=None):
    idx = pd.bdate_range("2005-01-03", "2025-12-31")
    n = len(idx)
    f = pd.DataFrame({f"f{i}": _ar(n, 10 + i) for i in range(6)}, index=idx)
    if shift_year:
        m = idx.year == shift_year
        f.loc[m, ["f0", "f1", "f2"]] += 8.0
    f["y"] = 0
    f["label_known_date"] = idx + pd.Timedelta(days=7)
    return f


def test_fold_history_fires_in_the_shifted_year_and_stays_quiet_otherwise():
    frame = _frame(shift_year=2020)
    from riskplatform.validation.walkforward import eligible_rows
    feats = [f"f{i}" for i in range(6)]
    rows = eligible_rows(frame, feats, "2006-01-01", "2024-01-01")
    h = fold_drift(rows, make_folds(2016, 2023), feats, split_fold, 10, 100, 0).set_index("fold")
    assert h.loc["wf_2020", "n_flagged"] >= 3
    assert h.loc["wf_2019", "n_flagged"] <= 3                         # may include chance flags, never the full set
    assert {"n_shifted", "n_out_of_range", "share_blind"} <= set(h.columns)


def test_monitor_summary_payload_and_status():
    cfg = {"monitoring": {"bins": 10, "window_days": 126, "null_draws": 60, "alert_share": 0.25, "range_share": 0.05, "seed": 1,
                          "max_data_age_bdays": 5},
           "validation": {"modeling_start": "2006-01-01", "final_holdout_start": "2024-01-01"}}
    feats = [f"f{i}" for i in range(6)]
    calm = monitor_summary(_frame(), cfg, make_folds(2016, 2018), feats)
    assert calm["status"] in ("ok", "review") and set(calm["latest"]["feature"]) == set(feats)
    shifted = _frame()
    shifted.loc[shifted.index >= shifted.index[-126], feats[:4]] += 10.0   # the latest window moves far away
    assert monitor_summary(shifted, cfg, make_folds(2016, 2018), feats)["status"] == "review"
    assert len(calm["fold_history"]) == 3 and calm["meta"]["window_days"] == 126
    assert 0.0 <= calm["share_blind"] <= 1.0 and isinstance(calm["blind_features"], list)


def test_fast_ks_matches_scipy_exactly_including_ties_and_unequal_sizes():
    from scipy.stats import ks_2samp

    rng = np.random.default_rng(8)
    for ref, cur in [(rng.normal(size=500), rng.normal(0.3, 1.2, size=60)),
                     (rng.integers(0, 15, size=400).astype(float), rng.integers(3, 20, size=40).astype(float)),   # heavy ties
                     (rng.normal(size=300), np.full(30, 0.0)),                                                    # constant window
                     (rng.normal(size=50), rng.normal(size=400) + 5)]:
        assert abs(ks_distance(ref, cur) - ks_2samp(cur, ref).statistic) < 1e-12


def test_power_does_not_depend_on_the_current_window_and_blindness_is_not_a_state_artifact():
    ref = pd.DataFrame({"a": _ar(3000, 4, phi=0.95)})
    low = pd.DataFrame({"a": np.full(126, ref["a"].mean() - 2.4 * ref["a"].std())})   # already far below normal
    mid = pd.DataFrame({"a": ref["a"].iloc[1000:1126].to_numpy()})
    d1 = feature_drift(ref, low, ["a"], draws=100, seed=2).iloc[0]
    d2 = feature_drift(ref, mid, ["a"], draws=100, seed=2).iloc[0]
    assert d1["power_up"] == d1["power_up"] and d1["flagged"] and not d2["flagged"]    # flagged now, not blind
    assert d1["detects_shift"] == d2["detects_shift"]                                   # same feature, same power verdict
    assert 0.0 <= d1["power_up"] <= 1.0 and 0.0 <= d1["power_down"] <= 1.0
    assert d1["detects_shift"] == (min(d1["power_up"], d1["power_down"]) >= 0.8)       # verdict follows the stated rule


def test_staleness_is_reported_from_the_latest_window_end():
    cfg = {"monitoring": {"bins": 10, "window_days": 126, "null_draws": 30, "alert_share": 0.25, "range_share": 0.05,
                          "seed": 1, "max_data_age_bdays": 5},
           "validation": {"modeling_start": "2006-01-01", "final_holdout_start": "2024-01-01"}}
    feats = [f"f{i}" for i in range(6)]
    frame = _frame()
    end = frame.index.max()
    fresh = monitor_summary(frame, cfg, make_folds(2016, 2016), feats, today=end + pd.Timedelta(days=3))
    old = monitor_summary(frame, cfg, make_folds(2016, 2016), feats, today=end + pd.Timedelta(days=60))
    assert not fresh["data_stale"] and old["data_stale"] and old["data_age_bdays"] > 30
