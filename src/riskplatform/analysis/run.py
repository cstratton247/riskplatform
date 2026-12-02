"""Assembles the RQ3 payload (JSON-ready) stored as serve.result['analysis_rq3']."""
from __future__ import annotations

import pandas as pd

from riskplatform.features.compute import BASE_FEATURES, FEATURE_DEFS
from riskplatform.reporting.publish import to_jsonable

from .diagnostics import calibration_summary, regime_performance, reliability
from .importance import (
    fold_group_importance,
    importance_by_regime,
    regime_from_vix,
    run_importance,
    summarize_coefficients,
    summarize_importance,
)

DISCLOSURES = [
    ("Importance is out-of-sample permutation importance: the rise in test-fold log loss when a column is "
    "shuffled in a fitted model. It describes what the model relies on, not what causes volatility."),
    ("Correlated features share credit when permuted singly, so single-feature deltas understate each "
    "feature; the group-level view permutes related features together and is the better guide."),
    ("Groups differ in size, and shuffling more columns together raises a group's delta mechanically; "
    "delta_per_feature divides by group size as a crude correction. Neither number is a causal effect."),
    ("Regime ROC-AUC intervals are 95% block-bootstrap intervals over the whole dated series; with few "
    "positive days in the calm regime they are wide, and an interval containing 0.5 means no demonstrated skill."),
    ("Regimes are defined by the VIX level on the forecast date (calm / normal / stressed) and are used "
    "only to group days for reporting. Regime PR-AUC is not comparable across regimes because base rates differ."),
    ("Folds overlap in no test day, but daily rows within a fold are dependent (5-day overlapping labels); "
    "calibration intervals therefore use a stationary block bootstrap."),
]


def feature_groups() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for d in FEATURE_DEFS:
        if not d.extended:
            groups.setdefault(d.group, []).append(d.name)
    return groups


def compute_analysis(frame: pd.DataFrame, preds: pd.DataFrame, cfg: dict, specs: dict,
                     folds: list, git_sha: str | None) -> dict:
    a, v, st = cfg["analysis"], cfg["validation"], cfg["stats"]
    r = a["regimes"]
    regime = regime_from_vix(frame["vix_level"], r["calm_max"], r["stressed_min"])
    chosen = {n: specs[n] for n in a["importance_models"] if n in specs}
    res = run_importance(frame, chosen, folds, list(BASE_FEATURES), v["modeling_start"],
                         v["final_holdout_start"], feature_groups(), a["permutation_repeats"], a["seed"], regime)
    models = [m for m in a["importance_models"] if m in set(preds["model"])]
    cal_models = sorted(set(models) | {m for m in ("har_logit", "vix_logit") if m in set(preds["model"])})
    groups = feature_groups()
    gi = summarize_importance(res["group_deltas"], "group")
    gi["n_features"] = gi["group"].map(lambda g: len(groups[g]))
    gi["delta_per_feature"] = gi["mean_delta"] / gi["n_features"]      # group size is NOT free: see disclosures
    return to_jsonable({
        "meta": {"git_sha": git_sha, "permutation_repeats": a["permutation_repeats"], "seed": a["seed"],
                 "regimes": r, "models": list(chosen)},
        "feature_importance": summarize_importance(res["features"], "feature"),
        "group_importance": gi,
        "group_importance_by_fold": fold_group_importance(res["group_deltas"]),
        "group_importance_by_regime": importance_by_regime(res["group_deltas"], "group"),
        "coefficients": summarize_coefficients(res["coefficients"]),
        "calibration": calibration_summary(preds, cal_models, a["calibration_bootstrap_draws"],
                                           st["mean_block_length"], a["seed"]),
        "reliability": reliability(preds, cal_models, a["reliability_bins"]),
        "regime_performance": regime_performance(preds, regime, cal_models, a["calibration_bootstrap_draws"],
                                                 st["mean_block_length"], a["seed"]),
        "disclosures": DISCLOSURES,
    })
