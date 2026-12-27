"""The integral ("avoided impact") decoupling measure and the original trend-area measure.

Definitions (country c, impact E, GDP Y, base years B, evaluation years W):
    I0      = sum_B E / sum_B Y                (base-period intensity)
    E_hat_t = I0 * Y_t                         (counterfactual: intensity frozen at I0)
    avoided = sum_W (E_hat_t - E_t)            (physical units, e.g. Mt)
    D       = avoided / sum_W E_hat_t = 1 - sum_W E_t / (I0 * sum_W Y_t)
D > 0: impact lower than it would have been at base-period intensity (decoupling).
D is unit-free and needs no trend fitting, crossing point or extrapolation horizon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="iso_code", columns="year", values=col)


def decoupling_score(df: pd.DataFrame, impact: str, gdp: str = "gdp", base_years=(2010, 2011, 2012),
                     eval_years=range(2013, 2020), per_capita: bool = False) -> pd.DataFrame:
    """Return per-country I0, avoided impact, D and the annual intensity decline rate.
    Countries with any missing value in base/eval years get NaN."""
    base, ev = list(base_years), list(eval_years)
    E, Y = _wide(df, impact), _wide(df, gdp)
    if per_capita:
        P = _wide(df, "population")
        E, Y = E / P, Y / P
    need = base + ev
    ok = E[need].notna().all(axis=1) & Y[need].notna().all(axis=1)
    I0 = E[base].sum(axis=1) / Y[base].sum(axis=1)
    E_hat = Y[ev].mul(I0, axis=0)
    avoided = (E_hat - E[ev]).sum(axis=1)
    D = avoided / E_hat.sum(axis=1)
    # companion: average annual decline of log intensity over base+eval period (OLS slope)
    t = np.array(need, dtype=float)
    lnI = np.log(E[need] / Y[need])
    rate = -lnI.apply(lambda r: np.polyfit(t, r.values, 1)[0], axis=1)
    # absolute change of the impact itself (mean evaluation year vs mean base year)
    e_change = E[ev].mean(axis=1) / E[base].mean(axis=1) - 1
    out = pd.DataFrame({"I0": I0, "avoided": avoided, "D": D, "rate": rate, "E_change": e_change})
    return out.where(ok)


def jackknife_bounds(df: pd.DataFrame, impact: str, base_years=(2010, 2011, 2012),
                     eval_years=range(2013, 2020), **kw) -> pd.DataFrame:
    """Leave-one-year-out (each base year, then each evaluation year): min/max of D."""
    base, ev = list(base_years), list(eval_years)
    runs = []
    for y in base:
        runs.append(decoupling_score(df, impact, base_years=[b for b in base if b != y], eval_years=ev, **kw).D)
    for y in ev:
        runs.append(decoupling_score(df, impact, base_years=base, eval_years=[e for e in ev if e != y], **kw).D)
    m = pd.concat(runs, axis=1)
    return pd.DataFrame({"D_min": m.min(axis=1), "D_max": m.max(axis=1)})


def annual_cagr(df: pd.DataFrame, col: str, y0: int, y1: int) -> pd.Series:
    W = _wide(df, col)
    return (W[y1] / W[y0]) ** (1 / (y1 - y0)) - 1


# ---------------- original measure (Valko 2020), for comparison only ----------------
def trend_area(df: pd.DataFrame, impact: str, gdp: str = "gdp", base_year: int = 2010,
               last_year: int = 2019, horizon: int | None = None) -> pd.Series:
    """Area between linear trends of the base-year-normalised GDP and impact series, from the
    trend crossing point (or the window start if they never cross inside it) to `horizon`
    (default: last_year). Linear trends are fitted on base_year..last_year."""
    horizon = horizon or last_year
    yrs = np.arange(base_year, last_year + 1)
    E, Y = _wide(df, impact), _wide(df, gdp)
    res = {}
    for c in E.index:
        e, y = E.loc[c, yrs], Y.loc[c, yrs]
        if e.isna().any() or y.isna().any():
            res[c] = np.nan
            continue
        b_e, a_e = np.polyfit(yrs, (e / e.iloc[0]).values, 1)
        b_y, a_y = np.polyfit(yrs, (y / y.iloc[0]).values, 1)
        if np.isclose(b_y, b_e):
            res[c] = 0.0
            continue
        t_star = (a_e - a_y) / (b_y - b_e)
        lo = min(max(t_star, base_year), horizon)
        # integral of (GDP trend - impact trend) from lo to horizon
        f = lambda t: (a_y - a_e) * t + 0.5 * (b_y - b_e) * t ** 2  # noqa: E731
        res[c] = f(horizon) - f(lo)
    return pd.Series(res)
