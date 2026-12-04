"""Container for everything the generated documents are built from."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ReportData:
    cfg: dict
    generated_utc: str
    git_sha: str | None
    manifest: dict | None
    holdout_md: str | None
    dq: pd.DataFrame                       # pipeline, check_name, severity, passed, entity, details
    n_configured_entities: int
    price_coverage: tuple[str, str]
    q: dict = field(default_factory=dict)  # quantile -> {fold_mean, per_fold_pr_auc, prevalence, tests, garch_tests}
    overlay: dict | None = None            # performance, tests, sensitivity, episodes
    risk: dict | None = None               # table, metrics, replays, joint, stress, mc
    trials: pd.DataFrame | None = None     # model, fits, configs
    feature_defs: list = field(default_factory=list)
    specs: dict = field(default_factory=dict)
    fixed: dict | None = None              # fixed-level label robustness: {'level': float, 'block': {...}} (like a q block)
    drift: dict | None = None              # payload from `riskplatform monitor` (serve.result['drift_latest'])
    analysis: dict | None = None           # RQ3 payload from `riskplatform analyze` (serve.result['analysis_rq3'])
    holdout: dict | None = None            # recomputed, record-verified holdout tables: first, last, cls, overlay, risk
    holdout_note: str | None = None        # why the rule-based holdout statements are absent, if they are

    @property
    def primary_q(self) -> float:
        return float(self.cfg["target"]["threshold_quantile"])

    @property
    def sensitivity_q(self) -> float | None:
        others = [q for q in self.q if abs(q - self.primary_q) > 1e-9]
        return others[0] if others else None
