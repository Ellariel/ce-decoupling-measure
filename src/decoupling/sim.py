"""Synthetic countries with a known intensity decline, to test estimators."""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_panel(n: int = 60, years=range(2005, 2020), seed: int = 0, noise: float = 0.02,
                   shock_prob: float = 0.5, return_clean: bool = False):
    """Each country: GDP growth g ~ U(0, 3%)/yr, true intensity decline r ~ U(0, 4%)/yr,
    AR(1) noise on both series and an optional 2009-style GDP shock (emissions respond with
    elasticity 0.7). Returns the noisy panel (columns iso_code, year, gdp, population, e) and the
    TRUE D computed from the noise-free series for base 2010-12 / eval 2013-19."""
    rng = np.random.default_rng(seed)
    yrs = np.array(list(years))
    rows, clean_rows, truth = [], [], {}
    for i in range(n):
        g, r = rng.uniform(0, 0.03), rng.uniform(0, 0.04)
        shock = np.zeros(len(yrs))
        if rng.random() < shock_prob:
            k = int(np.where(yrs == 2009)[0][0])
            shock[k] = -rng.uniform(0.02, 0.08)
        lnY_clean = np.log(100) + np.cumsum(np.full(len(yrs), g) + shock)
        lnE_clean = np.log(50) + np.cumsum(np.full(len(yrs), g) + 0.7 * shock - r)
        def ar1():
            e = np.zeros(len(yrs))
            for t in range(1, len(yrs)):
                e[t] = 0.5 * e[t - 1] + rng.normal(0, noise)
            return e
        lnY, lnE = lnY_clean + ar1(), lnE_clean + ar1()
        Y_c, E_c = np.exp(lnY_clean), np.exp(lnE_clean)
        b = np.isin(yrs, [2010, 2011, 2012]); w = (yrs >= 2013) & (yrs <= 2019)
        I0 = E_c[b].sum() / Y_c[b].sum()
        truth[f"S{i:03d}"] = 1 - E_c[w].sum() / (I0 * Y_c[w].sum())
        for t, yr in enumerate(yrs):
            rows.append((f"S{i:03d}", yr, np.exp(lnY[t]), 1.0, np.exp(lnE[t])))
            clean_rows.append((f"S{i:03d}", yr, Y_c[t], 1.0, E_c[t]))
    cols = ["iso_code", "year", "gdp", "population", "e"]
    noisy = pd.DataFrame(rows, columns=cols)
    if return_clean:
        return noisy, pd.Series(truth), pd.DataFrame(clean_rows, columns=cols)
    return noisy, pd.Series(truth)


def simulate_panel2(n: int = 200, years=range(2000, 2020), seed: int = 0, noise: float = 0.02,
                    noise_spread: float = 0.4, weather_sd: float = 0.02, decline_range=(0.0, 0.04),
                    shock_prob: float = 0.5, accel: float = 0.0, accel_share: float = 0.5, shock_year: int = 2009,
                    ar: float = 0.5, g_range=(0.0, 0.03)):
    """Richer simulator: country-specific noise scale (lognormal), a common AR(1) 'weather' factor acting on
    emissions with country loadings, GDP shocks in `shock_year` (default 2009; skipped if outside `years`), and optionally an extra intensity decline `accel`
    (per year, from 2013) for a random `accel_share` of countries.
    Returns (noisy panel, clean panel, meta with columns r, g, accel)."""
    rng = np.random.default_rng(seed)
    yrs = np.array(list(years)); T = len(yrs)
    w = np.zeros(T)
    for t in range(1, T):
        w[t] = ar * w[t - 1] + rng.normal(0, weather_sd)
    rows, crow, meta = [], [], []
    post = (yrs >= 2013).astype(float); post_t = np.maximum(yrs - 2012, 0).astype(float)
    for i in range(n):
        iso = f"S{i:03d}"
        g, r = rng.uniform(*g_range), rng.uniform(*decline_range)
        a = accel if rng.random() < accel_share else 0.0
        shock = np.zeros(T)
        if rng.random() < shock_prob and shock_year in yrs:
            shock[int(np.where(yrs == shock_year)[0][0])] = -rng.uniform(0.02, 0.08)
        lnY_c = np.log(100) + np.cumsum(np.full(T, g) + shock)
        lnE_c = np.log(50) + np.cumsum(np.full(T, g) + 0.7 * shock - r) - a * post_t
        sc = noise * rng.lognormal(0, noise_spread)
        def ar1():
            e = np.zeros(T)
            for t in range(1, T):
                e[t] = ar * e[t - 1] + rng.normal(0, sc)
            return e
        lnY = lnY_c + ar1(); lnE = lnE_c + ar1() + rng.uniform(0.5, 1.5) * w
        for t, yr in enumerate(yrs):
            rows.append((iso, yr, np.exp(lnY[t]), 1.0, np.exp(lnE[t])))
            crow.append((iso, yr, np.exp(lnY_c[t]), 1.0, np.exp(lnE_c[t])))
        meta.append((iso, r, g, a))
    cols = ["iso_code", "year", "gdp", "population", "e"]
    return (pd.DataFrame(rows, columns=cols), pd.DataFrame(crow, columns=cols),
            pd.DataFrame(meta, columns=["iso_code", "r", "g", "accel"]).set_index("iso_code"))
