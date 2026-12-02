"""Input-drift monitoring against the training window. Pure functions, database-free.

Three measurements per feature, comparing the latest window with the reference (training) period:

* KS distance (two-sample Kolmogorov-Smirnov statistic, bounded in [0, 1]): the FLAG for a shifted
  distribution. Its alert threshold is the 95th percentile of the same statistic over random CONTIGUOUS
  reference windows of the same length, which keeps the series' autocorrelation. About 5% of features
  would be flagged by chance if nothing changed.
* Out-of-range share: the fraction of window days outside the reference min-max, i.e. where the fitted
  models are extrapolating (trees return constants there). Flagged when it reaches `range_share`.
* PSI: reported for familiarity, NOT used to flag. Version 1 flagged on PSI, but PSI is capped (about
  ln(1/eps) when a whole window lands in one bin) and persistent features routinely do that against
  years of history, so their threshold sat at the cap and they could never be flagged.

Each feature also gets a power test, independent of today's values: random contiguous reference windows
are shifted by +2 and by -2 reference sds and the share that would be flagged is reported as `power_up` /
`power_down`. `detects_shift` is True when both reach `probe_power` (default 0.8); the others are features
the monitor is blind to in at least one direction, and the summary lists them.
Data freshness is reported too, because a monitor on stale data is worse than none.
Uses features only, never labels or outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4


class Binner:
    """Bins fixed by reference quantiles; open-ended at both tails."""

    def __init__(self, ref, bins: int = 10):
        ref = np.asarray(ref, float)
        ref = ref[np.isfinite(ref)]
        if len(ref) < bins * 5:
            raise ValueError("reference too short for the requested number of bins")
        self.edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
        self.k = len(self.edges) + 1
        self.ref_p = self._props(ref)

    def _props(self, x) -> np.ndarray:
        idx = np.searchsorted(self.edges, np.asarray(x, float), side="right")
        p = np.clip(np.bincount(idx, minlength=self.k) / len(x), EPS, None)
        return p / p.sum()

    def psi(self, x) -> float:
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return float("nan")
        c, r = self._props(x), self.ref_p
        return float(np.sum((c - r) * np.log(c / r)))


def psi(ref, cur, bins: int = 10) -> float:
    return Binner(ref, bins).psi(cur)


class KSRef:
    """Exact two-sample KS distance of any window against a fixed reference, with the reference sorted once.
    The supremum of |F_window - F_ref| is attained at a sample point, so it is evaluated at every reference
    point and every window point using right-continuous empirical CDFs (tie-correct)."""

    def __init__(self, ref):
        r = np.asarray(ref, float)
        self.rs = np.sort(r[np.isfinite(r)])
        self.n = len(self.rs)
        self.f_ref_at_ref = np.searchsorted(self.rs, self.rs, side="right") / self.n

    def distance(self, cur) -> float:
        c = np.asarray(cur, float)
        cs = np.sort(c[np.isfinite(c)])
        m = len(cs)
        if m == 0:
            return float("nan")
        at_ref = np.abs(np.searchsorted(cs, self.rs, side="right") / m - self.f_ref_at_ref).max()
        at_win = np.abs(np.searchsorted(cs, cs, side="right") / m - np.searchsorted(self.rs, cs, side="right") / self.n).max()
        return float(max(at_ref, at_win))


def ks_distance(ref, cur) -> float:
    return KSRef(ref).distance(cur)


def null_ks(ref, window: int, draws: int, rng: np.random.Generator, kr: KSRef | None = None) -> np.ndarray:
    """KS distance of random contiguous reference windows of length `window` against the reference."""
    ref = np.asarray(ref, float)
    ref = ref[np.isfinite(ref)]
    if window > len(ref):
        raise ValueError("window longer than the reference")
    kr = kr or KSRef(ref)
    starts = rng.integers(0, len(ref) - window + 1, size=draws)
    return np.array([kr.distance(ref[s:s + window]) for s in starts])


def _flags(r: np.ndarray, c: np.ndarray, ks_thr: float, range_share: float, kr: KSRef) -> tuple[float, float, bool, bool]:
    ks = kr.distance(c)
    out = float(np.mean((c < r.min()) | (c > r.max())))
    return ks, out, bool(ks > ks_thr), bool(out >= range_share)


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, features: list[str], bins: int = 10,
                  draws: int = 500, seed: int = 0, range_share: float = 0.05, probe_sd: float = 2.0,
                  probe_draws: int = 60, probe_power: float = 0.8) -> pd.DataFrame:
    """One row per feature with the three measurements, the flags and the blindness probe."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in features:
        r = ref[f].dropna().to_numpy(float)
        c = cur[f].dropna().to_numpy(float)
        if len(c) < 5:
            rows.append({"feature": f, "ks": np.nan, "ks_null_p95": np.nan, "shifted": False, "psi": np.nan,
                         "share_outside_range": np.nan, "out_of_range": False, "flagged": False,
                         "power_up": np.nan, "power_down": np.nan, "detects_shift": False, "mean_shift_sd": np.nan, "n_ref": len(r), "n_cur": len(c)})
            continue
        kr = KSRef(r)
        thr = float(np.quantile(null_ks(r, len(c), draws, rng, kr), 0.95))
        ks, out, shifted, oor = _flags(r, c, thr, range_share, kr)
        sd = r.std(ddof=1)
        pu = pd_ = np.nan
        if sd > 0:                                                    # power: typical historical windows, shifted both ways
            starts = rng.integers(0, len(r) - len(c) + 1, size=probe_draws)
            hit = {1: 0, -1: 0}
            for st in starts:
                w = r[st:st + len(c)]
                for sign in (1, -1):
                    _, _, a, b = _flags(r, w + sign * probe_sd * sd, thr, range_share, kr)
                    hit[sign] += bool(a or b)
            pu, pd_ = hit[1] / probe_draws, hit[-1] / probe_draws
        rows.append({"feature": f, "ks": ks, "ks_null_p95": thr, "shifted": shifted, "psi": Binner(r, bins).psi(c),
                     "share_outside_range": out, "out_of_range": oor, "flagged": shifted or oor,
                     "power_up": pu, "power_down": pd_,
                     "detects_shift": bool(sd > 0 and min(pu, pd_) >= probe_power),
                     "mean_shift_sd": float((c.mean() - r.mean()) / sd) if sd > 0 else np.nan,
                     "n_ref": len(r), "n_cur": len(c)})
    return pd.DataFrame(rows)


def fold_drift(rows: pd.DataFrame, folds: list, features: list[str], split, bins: int, draws: int, seed: int,
               **kw) -> pd.DataFrame:
    """Flag counts per walk-forward year (that year's features vs the training window used for it;
    development data only). Descriptive: it shows how often the monitor fires, not which years 'should' fire."""
    out = []
    for fold in folds:
        train, test = split(rows, fold)
        if train.empty or test.empty:
            continue
        d = feature_drift(train, test, features, bins, draws, seed, **kw)
        top = d.sort_values("ks", ascending=False).head(3)
        out.append({"fold": fold.label, "n_days": len(test), "n_features": len(d),
                    "n_shifted": int(d["shifted"].sum()), "n_out_of_range": int(d["out_of_range"].sum()),
                    "n_flagged": int(d["flagged"].sum()), "share_flagged": float(d["flagged"].mean()),
                    "share_blind": float((~d["detects_shift"]).mean()),
                    "top_features": ", ".join(f"{r.feature} ({r.ks:.2f})" for r in top.itertuples())})
    return pd.DataFrame(out)


def monitor_summary(frame: pd.DataFrame, cfg: dict, folds: list, features: list[str], today=None) -> dict:
    """JSON-ready drift payload: the fold history (how often it fires), the latest window, and data freshness."""
    from riskplatform.validation.walkforward import eligible_rows, split_fold

    m, v = cfg["monitoring"], cfg["validation"]
    kw = {"range_share": m["range_share"], "probe_sd": m.get("probe_sd", 2.0), "probe_power": m.get("probe_power", 0.8)}
    rows = eligible_rows(frame, features, v["modeling_start"], v["final_holdout_start"])
    history = fold_drift(rows, folds, features, split_fold, m["bins"], m["null_draws"], m["seed"], **kw)
    cur = frame[features].dropna(how="all").tail(m["window_days"])
    latest = feature_drift(rows, cur, features, m["bins"], m["null_draws"], m["seed"], **kw)
    share = float(latest["flagged"].mean())
    blind = latest.loc[~latest["detects_shift"], "feature"].tolist()
    end = cur.index.max()
    now = pd.Timestamp(today) if today is not None else pd.Timestamp.now().normalize()
    age = int(np.busday_count(end.date(), now.date()))
    limit = int(m.get("max_data_age_bdays", 5))
    return {
        "meta": {"window_days": m["window_days"], "bins": m["bins"], "null_draws": m["null_draws"],
                 "alert_share": m["alert_share"], "range_share": m["range_share"],
                 "probe_sd": kw["probe_sd"], "probe_power": kw["probe_power"],
                 "window_start": cur.index.min(), "window_end": end,
                 "reference_start": rows.index.min(), "reference_end": rows.index.max()},
        "status": "review" if share >= m["alert_share"] else "ok",
        "data_age_bdays": age, "data_stale": age > limit, "max_data_age_bdays": limit,
        "share_flagged": share, "blind_features": blind, "share_blind": len(blind) / len(latest),
        "latest": latest, "fold_history": history,
        "notes": [
            ("The shift flag uses the KS distance, thresholded at the 95th percentile of the same statistic over random "
            "contiguous reference windows of the same length; about 5% of features would be flagged by chance if nothing changed."),
            ("A feature is also flagged when its share of window days outside the training min-max reaches the configured "
            "range_share (the models extrapolate there)."),
            "PSI is reported but not used to flag: it is capped, and for persistent features its threshold sat at the cap.",
            ("`blind_features` lists features whose power to detect a shift of probe_sd reference standard deviations, up or "
            "down, is below probe_power on typical historical windows; the test does not depend on today's values."),
            "Status describes the latest window only; `data_stale` says whether that window is recent enough to trust.",
            ("alert_share, range_share and probe settings are policy choices set in config, not tuned on results. Only features "
            "are examined, never labels or outcomes, and nothing here changes any model."),
        ],
    }
