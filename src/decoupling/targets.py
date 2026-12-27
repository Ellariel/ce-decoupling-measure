"""Target adequacy for the material footprint: required annual intensity decline to reach a policy target versus the rate achieved."""
from __future__ import annotations
import numpy as np, pandas as pd

TARGETS = {
    "T-FL Flanders: -30% per capita vs 2012 by 2030": dict(kind="relative", per_capita=True, base=2012, cut=0.30, year=2030),
    "T-NL Netherlands: -15% vs 2016 by 2035": dict(kind="relative", per_capita=False, base=2016, cut=0.15, year=2035),
    "T-FI Finland: no rise above 2015 by 2035": dict(kind="relative", per_capita=False, base=2015, cut=0.0, year=2035),
    "T-JP Japan: 11 t/cap by 2030": dict(kind="level", per_capita=True, level=11.0, year=2030),
    "T-DE Germany: 8 t/cap by 2045": dict(kind="level", per_capita=True, level=8.0, year=2045),
    "T-AT Austria: 7 t/cap by 2050": dict(kind="level", per_capita=True, level=7.0, year=2050),
}
F0_YEARS, F0_CENTRE = (2022, 2023, 2024), 2023


def required_rate(f0, fH, n, g):
    """Annual intensity decline r with f0 * ((1-r)(1+g))^n = fH."""
    return 1.0 - (np.asarray(fH, float) / np.asarray(f0, float)) ** (1.0 / n) / (1.0 + g)


def levels(rmc: pd.DataFrame, pop: pd.DataFrame, years, per_capita: bool) -> pd.Series:
    """Mean footprint over `years`, per capita (tonnes) or total (tonnes)."""
    a = rmc.pivot(index="iso_code", columns="year", values="rmc"); b = pop.pivot(index="iso_code", columns="year", values="population")
    x = a / b if per_capita else a
    return x[list(years)].mean(axis=1, skipna=False)


def target_level(rmc, pop, spec) -> pd.Series:
    if spec["kind"] == "level":
        return pd.Series(spec["level"], index=levels(rmc, pop, F0_YEARS, spec["per_capita"]).index)
    b = spec["base"]
    return (1 - spec["cut"]) * levels(rmc, pop, (b - 1, b, b + 1), spec["per_capita"])


def achieved_rate(D, n: float = 5.0):
    """Discrete annual intensity decline implied by D: I_eval/I_base = 1 - D over n years, so r = 1 - (1 - D)^(1/n).
    Same (discrete) convention as required_rate."""
    return 1.0 - (1.0 - np.asarray(D, float)) ** (1.0 / n)


def effective_years(Y: pd.DataFrame, base=(2010, 2011, 2012), ev=tuple(range(2013, 2020))) -> pd.Series:
    """Distance between the centre of the base period (equal-weight geometric mean) and the GDP-weighted centre of the
    evaluation period (the evaluation intensity is a ratio of sums, i.e. a GDP-weighted mean of annual intensities)."""
    ev = list(ev); w = Y[ev].div(Y[ev].sum(axis=1), axis=0)
    return (w * np.array(ev, float)).sum(axis=1) - np.mean(base)


def classify(f0, fH, r_req, r_lo, r_hi) -> pd.Series:
    """'on track' (paper: compatible) if the lower bound of the achieved rate reaches the required rate, 'off track'
    (not compatible) if the upper bound stays below it, 'met' (already below) if the footprint is already at or under
    the target level, else 'uncertain' (indeterminate)."""
    out = pd.Series("uncertain", index=f0.index)
    out[r_lo >= r_req] = "on track"; out[r_hi < r_req] = "off track"; out[f0 <= fH] = "met"
    return out.where(f0.notna() & fH.notna())
