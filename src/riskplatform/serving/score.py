"""Production scoring: train the declared champion on every labeled row and score the newest,
still-unlabeled days. Pure helpers are separate from database I/O so they can be tested."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from riskplatform.features.compute import BASE_FEATURES
from riskplatform.validation.walkforward import eligible_rows

NO_CUT = "2100-01-01"


def split_for_scoring(frame: pd.DataFrame, modeling_start) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training rows, rows to score). Scored rows are the newest days with complete features and no label yet."""
    train = eligible_rows(frame, list(BASE_FEATURES), modeling_start, NO_CUT)
    complete = frame[list(BASE_FEATURES)].notna().all(axis=1)
    tail = frame[(frame["y"].isna()) & complete & (frame.index > train.index.max())]
    return train, tail


def signal_payload(
    *, model: str, model_version_id: int, probs: pd.Series, train: pd.DataFrame, frame: pd.DataFrame,
    chosen_params: dict | None, cfg: dict, git_sha: str | None,
) -> dict:
    as_of = probs.index.max()
    q = cfg["target"]["threshold_quantile"]
    row = frame.loc[as_of]
    thr = row.get("threshold")
    thr = float(thr) if thr is not None and not np.isnan(thr) else None
    base = float(train["y"].astype(int).tail(250).mean())
    horizon = cfg["target"]["horizon_days"]
    desc = (f"Estimated probability that realized S&P 500 volatility over the next {horizon} trading days exceeds "
            + (f"{thr:.1%} annualized (the trailing {cfg['target']['threshold_lookback_obs']}-day {q:.0%} quantile)"
               if thr is not None else "its trailing threshold")
            + f". The recent base rate is {base:.1%}.")
    return {
        "as_of_date": as_of.date().isoformat(), "probability": float(probs.loc[as_of]), "model": model,
        "model_version_id": int(model_version_id), "trained_through": train.index.max().date().isoformat(),
        "n_train": int(len(train)), "base_rate_last_250": base, "threshold_vol": thr,
        "rv_5d": float(row["rv_5d"]), "rv_21d": float(row["rv_21d"]), "vix_level": float(row["vix_level"]),
        "recent": [{"as_of_date": d.date().isoformat(), "probability": float(p)} for d, p in probs.items()],
        "chosen_hyperparameters": chosen_params, "description": desc,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_sha": git_sha,
        "caveat": "Research model; not for trading or capital decisions.",
    }


SPEC_FACTORIES = {"random_forest": "random_forest", "logit_tuned": "logit_tuned", "hist_gb": "hist_gb"}


def run_score(engine, cfg: dict, repo: Path, force: bool = False) -> dict:
    from sqlalchemy import text

    from riskplatform.features.store import finish_run, start_run
    from riskplatform.ingest.prices import _git_sha
    from riskplatform.models import learners
    from riskplatform.validation.freeze import RESULTS_NAME
    from riskplatform.validation.store import frame_hash, label_name, load_modeling_frame

    if not force and not (repo / "freeze" / RESULTS_NAME).exists():
        raise RuntimeError("The final holdout has not been evaluated. Run `riskplatform holdout` first "
                           "(production scoring trains on the holdout period), or pass --force.")
    name = cfg["overlay"]["primary_model"]
    spec = getattr(learners, SPEC_FACTORIES[name])()
    frame = load_modeling_frame(engine, cfg)
    train, tail = split_for_scoring(frame, cfg["validation"]["modeling_start"])
    if tail.empty:
        raise RuntimeError("No unlabeled days with complete features to score.")
    probs = pd.Series(spec.fit_predict(train, tail), index=tail.index)
    best = min(spec.trial_log, key=lambda t: t["score"])["params"] if spec.trial_log else None

    run_id = start_run(engine, "score")
    try:
        with engine.begin() as conn:
            ld = conn.execute(text("select label_def_id from ml.label_definition where name = :n and version = 1"),
                              {"n": label_name(cfg)}).scalar_one()
            asset = conn.execute(text("select asset_id from ref.asset where ticker = :t"),
                                 {"t": cfg["target"]["asset"]}).scalar_one()
            fset = conn.execute(text("select feature_set_id from feat.feature_set where name = 'base' and version = 1")
                                ).scalar_one_or_none()
            conn.execute(text("update ml.model_version set status = 'retired' where label_def_id = :ld and "
                              "track = 'classification' and purpose = 'production' and status = 'champion'"), {"ld": ld})
            mv = conn.execute(
                text("insert into ml.model_version (name, family, track, purpose, fold_label, label_def_id, feature_set_id, "
                     "train_start, train_end, hyperparameters, data_hash, git_sha, status) values "
                     "(:n, :fam, 'classification', 'production', :fl, :ld, :fs, :ts, :te, cast(:hp as jsonb), :dh, :sha, 'champion') "
                     "returning model_version_id"),
                {"n": name, "fam": spec.family, "fl": f"prod_{probs.index.max().date()}", "ld": ld, "fs": fset,
                 "ts": train.index.min().date(), "te": train.index.max().date(),
                 "hp": json.dumps({**spec.hyperparameters, "features": spec.features, "chosen": best}),
                 "dh": frame_hash(frame), "sha": _git_sha() or "unknown"}).scalar_one()
            conn.execute(text("insert into ml.prediction (model_version_id, asset_id, as_of_date, probability) "
                              "values (:mv, :a, :d, :p)"),
                         [{"mv": mv, "a": asset, "d": d.date(), "p": float(p)} for d, p in probs.items()])
            payload = signal_payload(model=name, model_version_id=mv, probs=probs, train=train, frame=frame,
                                     chosen_params=best, cfg=cfg, git_sha=_git_sha())
            conn.execute(text("insert into serve.result (key, payload, git_sha, run_id) values "
                              "('signal_latest', cast(:p as jsonb), :g, :r) on conflict (key) do update set "
                              "payload = excluded.payload, created_at = now(), git_sha = excluded.git_sha, run_id = excluded.run_id"),
                         {"p": json.dumps(payload), "g": payload["git_sha"], "r": run_id})
    except Exception as exc:
        finish_run(engine, run_id, 0, error=f"{type(exc).__name__}: {exc}")
        raise
    finish_run(engine, run_id, len(probs))
    return payload
