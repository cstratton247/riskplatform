"""VaR / ES backtests: Kupiec, Christoffersen, Basel traffic light, ES ratio. Database-free."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlog1py, xlogy


def exceptions(r: pd.Series, var: pd.Series) -> pd.Series:
    """1 when the loss exceeded VaR (r < -VaR)."""
    return (r < -var).astype(int)


def kupiec_pof(x: int, n: int, p: float) -> dict:
    """Proportion-of-failures LR test of the exception rate against p."""
    phat = x / n
    ll_null = xlog1py(n - x, -p) + xlogy(x, p)
    ll_alt = xlog1py(n - x, -phat) + xlogy(x, phat)
    lr = float(max(-2 * (ll_null - ll_alt), 0.0))
    return {"lr": lr, "p": float(stats.chi2.sf(lr, 1))}


def christoffersen_independence(i: np.ndarray) -> dict:
    """LR test that exceptions do not cluster (first-order Markov independence)."""
    i = np.asarray(i, int)
    prev, cur = i[:-1], i[1:]
    n00 = int(((prev == 0) & (cur == 0)).sum())
    n01 = int(((prev == 0) & (cur == 1)).sum())
    n10 = int(((prev == 1) & (cur == 0)).sum())
    n11 = int(((prev == 1) & (cur == 1)).sum())
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    ll_null = xlog1py(n00 + n10, -pi) + xlogy(n01 + n11, pi)
    ll_alt = (xlog1py(n00, -pi01) + xlogy(n01, pi01) + xlog1py(n10, -pi11) + xlogy(n11, pi11))
    lr = float(max(-2 * (ll_null - ll_alt), 0.0))
    return {"lr": lr, "p": float(stats.chi2.sf(lr, 1)), "n01": n01, "n11": n11}


def conditional_coverage(i: np.ndarray, p: float) -> dict:
    kup = kupiec_pof(int(np.sum(i)), len(i), p)
    ind = christoffersen_independence(i)
    lr = kup["lr"] + ind["lr"]
    return {"lr": lr, "p": float(stats.chi2.sf(lr, 2))}


def basel_zone(exceptions_in_250: int) -> str:
    """Basel traffic light for 99% VaR over 250 trading days."""
    if exceptions_in_250 <= 4:
        return "green"
    return "yellow" if exceptions_in_250 <= 9 else "red"


def traffic_light_shares(i: np.ndarray, window: int = 250) -> dict:
    i = np.asarray(i, int)
    if len(i) < window:
        return {"green": np.nan, "yellow": np.nan, "red": np.nan}
    counts = np.convolve(i, np.ones(window, int), mode="valid")
    zones = pd.Series([basel_zone(c) for c in counts]).value_counts(normalize=True)
    return {z: float(zones.get(z, 0.0)) for z in ("green", "yellow", "red")}


def es_ratio(r: pd.Series, es: pd.Series, exc: pd.Series) -> float:
    """Mean realized loss on exception days over mean predicted ES on those days (~1 if ES is right)."""
    mask = exc.astype(bool)
    if mask.sum() == 0:
        return np.nan
    return float((-r[mask]).mean() / es[mask].mean())


def es_exceedance_test(r: pd.Series, es: pd.Series, exc: pd.Series, draws: int = 4000, seed: int = 0) -> dict:
    """Formal expected-shortfall test on exception days (McNeil-Frey style, scale-free form).

    On a day the loss exceeds VaR, u = loss / predicted ES - 1 has conditional mean zero if the ES forecast
    is right (ES_t is known before the loss). H0: mean(u) = 0. Reported: mean_u (positive = ES too low, i.e.
    tail losses understated), a studentized bootstrap two-sided p-value, and the one-sided p for 'ES too low'.
    The bootstrap resamples exception days as if independent; clustered crisis exceptions make that mildly
    optimistic, so treat borderline p-values as suggestive. NaN when there are fewer than 5 exceptions.
    """
    mask = exc.astype(bool)
    n = int(mask.sum())
    nan = {"n": n, "mean_u": np.nan, "t": np.nan, "p_two": np.nan, "p_low": np.nan}
    if n < 5:
        return nan
    u = (-r[mask] / es[mask]).to_numpy(float) - 1.0
    sd = u.std(ddof=1)
    if sd == 0:
        return nan
    t_obs = u.mean() / (sd / np.sqrt(n))
    centered = u - u.mean()                                    # impose H0 before resampling
    rng = np.random.default_rng(seed)
    idx = rng.integers(n, size=(draws, n))
    b = centered[idx]
    bs = b.std(axis=1, ddof=1)
    ok = bs > 0
    tb = b.mean(axis=1)[ok] / (bs[ok] / np.sqrt(n))
    # (1 + count) / (1 + draws): a bootstrap p-value is never exactly zero
    p_two = (1 + np.sum(np.abs(tb) >= abs(t_obs))) / (1 + len(tb))
    p_low = (1 + np.sum(tb >= t_obs)) / (1 + len(tb))
    return {"n": n, "mean_u": float(u.mean()), "t": float(t_obs), "p_two": float(p_two), "p_low": float(p_low)}


def backtest_table(r: pd.Series, estimates: dict, start, end) -> pd.DataFrame:
    """`estimates` maps (method, confidence) -> DataFrame with 'var' and 'es' columns."""
    rows = []
    idx = r.loc[start:end].index
    for (method, conf), est in estimates.items():
        e = est.reindex(idx)
        ok = e["var"].notna() & r.reindex(idx).notna()
        rr, vv, ee = r.reindex(idx)[ok], e["var"][ok], e["es"][ok]
        exc = exceptions(rr, vv)
        n, x, p = len(rr), int(exc.sum()), 1 - conf
        kup = kupiec_pof(x, n, p)
        ind = christoffersen_independence(exc.to_numpy())
        cc = conditional_coverage(exc.to_numpy(), p)
        esx = es_exceedance_test(rr, ee, exc)
        shares = traffic_light_shares(exc.to_numpy()) if abs(conf - 0.99) < 1e-9 else {}
        rows.append({
            "method": method, "conf": conf, "n": n, "expected": round(n * p, 1), "exceptions": x,
            "rate": x / n, "kupiec_p": kup["p"], "indep_p": ind["p"], "cc_p": cc["p"],
            "es_ratio": es_ratio(rr, ee, exc), "es_mean_dev": esx["mean_u"], "es_test_p": esx["p_two"], "avg_var": float(vv.mean()),
            "basel_green": shares.get("green", np.nan), "basel_yellow": shares.get("yellow", np.nan),
            "basel_red": shares.get("red", np.nan),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["es_test_p_holm"] = _holm_nan(out["es_test_p"].to_numpy(float))   # one family: every method x level
    return out


def _holm_nan(p: np.ndarray) -> np.ndarray:
    """Holm adjustment over the finite entries only (tests with too few exceptions stay NaN)."""
    from riskplatform.validation.stats import holm

    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = holm(p[ok])
    return out
