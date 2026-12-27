"""Improved decoupling measure: smoothed baseline, uncertainty, decomposition, rolling validation.

D = 1 - sum_eval E / (I0 * sum_eval Y), where I0 is an estimate of the intensity at the END of the base
period (the level the evaluation starts from). Estimators differ in how I0 is estimated from noisy base years.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, theilslopes

from . import measure

# name -> (method, base length)
ESTIMATORS = {
    "last1": ("last", 1), "mean3": ("mean", 3),
    "ols5": ("ols", 5), "ols7": ("ols", 7), "ols9": ("ols", 9),
    "theil7": ("theil", 7), "llt8": ("llt", 8),
}


# --------------------------------------------------------------------------- baseline estimators
def end_value_matrix(Y: np.ndarray, t: np.ndarray, method: str, at: float | None = None) -> np.ndarray:
    """Vectorised estimate of ln I at year `at` (default: the last base year). Y: (n_series, len(t))."""
    at = t[-1] if at is None else at
    if method == "last":
        return Y[:, -1]
    if method == "mean":
        return Y.mean(axis=1)
    if method == "ols":
        tc = t - t.mean()
        b = (Y - Y.mean(axis=1, keepdims=True)) @ tc / (tc @ tc)
        return Y.mean(axis=1) + b * (at - t.mean())
    out = np.empty(len(Y))
    for i, y in enumerate(Y):
        if method == "theil":
            s, ic, _, _ = theilslopes(y, t)
            out[i] = ic + s * at
        elif method == "llt":
            from statsmodels.tsa.statespace.structural import UnobservedComponents
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = UnobservedComponents(y, "local linear trend").fit(disp=False)
                out[i] = r.smoothed_state[0, -1]
            except Exception:
                b, a = np.polyfit(t, y, 1); out[i] = a + b * at
        else:
            raise ValueError(method)
    return out


def _wide(df, col):
    return df.pivot(index="iso_code", columns="year", values=col)


def score(df: pd.DataFrame, impact: str, estimator: str = "ols7", base_end: int = 2012,
          eval_years=range(2013, 2020), gdp: str = "gdp") -> pd.Series:
    """Improved D for every country. NaN where data are missing."""
    method, L = ESTIMATORS[estimator]
    return score_wide(_wide(df, impact), _wide(df, gdp), method, L, base_end, list(eval_years))


def score_wide(E: pd.DataFrame, Y: pd.DataFrame, method: str, L: int, base_end: int, ev: list[int],
               base: list[int] | None = None) -> pd.Series:
    """`base` overrides the contiguous window (used for split-half reliability); I0 is then the estimate at base[-1]."""
    base = list(base) if base is not None else list(range(base_end - L + 1, base_end + 1))
    need = base + ev
    ok = (E[need].notna().all(axis=1) & Y[need].notna().all(axis=1)).values
    D = np.full(len(E), np.nan)
    if ok.any():
        lnI = np.log(E.loc[ok, base].values / Y.loc[ok, base].values)
        I0 = np.exp(end_value_matrix(lnI, np.array(base, float), method, at=base_end))
        D[ok] = 1 - E.loc[ok, ev].values.sum(axis=1) / (I0 * Y.loc[ok, ev].values.sum(axis=1))
    return pd.Series(D, index=E.index)


def additional_score(df: pd.DataFrame, impact: str, base_end: int = 2012, L: int = 7,
                     eval_years=range(2013, 2020), gdp: str = "gdp") -> pd.Series:
    """'Additional' decoupling: counterfactual keeps the PRE-PERIOD intensity trend going instead of freezing it.
    D_add > 0 means the country decoupled faster than its own past trend."""
    E, Y = _wide(df, impact), _wide(df, gdp)
    ev = list(eval_years); base = list(range(base_end - L + 1, base_end + 1)); t = np.array(base, float)
    ok = (E[base + ev].notna().all(axis=1) & Y[base + ev].notna().all(axis=1)).values
    out = np.full(len(E), np.nan)
    lnI = np.log(E.loc[ok, base].values / Y.loc[ok, base].values)
    tc = t - t.mean(); b = (lnI - lnI.mean(1, keepdims=True)) @ tc / (tc @ tc)
    end = lnI.mean(1) + b * (t[-1] - t.mean())
    te = np.array(ev, float) - base_end
    I_t = np.exp(end[:, None] + b[:, None] * te[None, :])
    Ehat = I_t * Y.loc[ok, ev].values
    out[ok] = 1 - E.loc[ok, ev].values.sum(axis=1) / Ehat.sum(axis=1)
    return pd.Series(out, index=E.index)


# --------------------------------------------------------------------------- uncertainty
def bootstrap_D(df: pd.DataFrame, impact: str, estimator: str = "ols7", base_end: int = 2012,
                eval_years=range(2013, 2020), fit_start: int | None = None, n_boot: int = 300,
                block: int = 3, seed: int = 0, gdp: str = "gdp", level: float = 0.90):
    """Residual moving-block bootstrap of log intensity around a quadratic trend, GDP held fixed.
    Only vectorisable estimators (last/mean/ols) are supported."""
    method, L = ESTIMATORS[estimator]
    assert method in ("last", "mean", "ols")
    rng = np.random.default_rng(seed)
    E, Y = _wide(df, impact), _wide(df, gdp)
    ev = list(eval_years); base = list(range(base_end - L + 1, base_end + 1))
    fit_start = fit_start or min(base)
    span = list(range(fit_start, max(ev) + 1)); T = len(span)
    ok = (E[span].notna().all(axis=1) & Y[span].notna().all(axis=1)).values
    ib = [span.index(y) for y in base]; ie = [span.index(y) for y in ev]
    tb = np.array(base, float); t = np.array(span, float)
    boots = np.full((len(E), n_boot), np.nan); point = np.full(len(E), np.nan)
    nb = int(np.ceil(T / block))
    for k in np.where(ok)[0]:
        lnI = np.log(E.iloc[k][span].values / Y.iloc[k][span].values)
        c = np.polyfit(t - t.mean(), lnI, 2); fit = np.polyval(c, t - t.mean())
        res = (lnI - fit) * np.sqrt(T / (T - 3))
        starts = rng.integers(0, T, size=(n_boot, nb))
        idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % T).reshape(n_boot, -1)[:, :T]
        lnI_b = fit[None, :] + res[idx]
        Yv = Y.iloc[k][span].values
        I0 = np.exp(end_value_matrix(lnI_b[:, ib], tb, method))
        Eev = (np.exp(lnI_b[:, ie]) * Yv[ie][None, :]).sum(axis=1)
        boots[k] = 1 - Eev / (I0 * Yv[ie].sum())
        I0p = np.exp(end_value_matrix(lnI[ib][None, :], tb, method))[0]
        point[k] = 1 - E.iloc[k][ev].values.sum() / (I0p * Yv[ie].sum())
    a = (1 - level) / 2
    out = pd.DataFrame({"D": point, "lo": np.nanquantile(boots, a, axis=1), "hi": np.nanquantile(boots, 1 - a, axis=1),
                        "p_pos": np.nanmean(boots > 0, axis=1)}, index=E.index).where(pd.Series(ok, index=E.index))
    return out, pd.DataFrame(boots, index=E.index)


def tiers(point: pd.Series, boots: pd.DataFrame, hi_p: float = 0.9) -> pd.Series:
    """'high' / 'low' if the country is above/below the cross-country median in >= hi_p of bootstrap draws."""
    med = boots.median(axis=0)
    p_above = (boots.gt(med, axis=1)).mean(axis=1)
    t = pd.Series("uncertain", index=point.index)
    t[p_above >= hi_p] = "high"; t[p_above <= 1 - hi_p] = "low"
    return t.where(point.notna())


# --------------------------------------------------------------------------- decomposition and targets
def kaya_lmdi(df: pd.DataFrame, base_years=(2010, 2011, 2012), eval_years=range(2013, 2020)) -> pd.DataFrame:
    """Split avoided CO2 (vs frozen base intensity) exactly into an energy-efficiency effect (primary energy per
    GDP) and a decarbonisation effect (CO2 per unit of primary energy), via LMDI-I."""
    b, ev = list(base_years), list(eval_years)
    CO2, EN, Y = _wide(df, "co2"), _wide(df, "primary_energy_consumption"), _wide(df, "gdp")
    e0 = EN[b].sum(axis=1) / Y[b].sum(axis=1); c0 = CO2[b].sum(axis=1) / EN[b].sum(axis=1)
    I0 = e0 * c0
    Ehat = Y[ev].mul(I0, axis=0); E = CO2[ev]
    with np.errstate(divide="ignore", invalid="ignore"):
        Lm = (Ehat - E) / np.log(Ehat / E)
    Lm = Lm.where((Ehat - E).abs() > 1e-9, E)
    eff = Lm * (-np.log((EN[ev] / Y[ev]).div(e0, axis=0)))
    carb = Lm * (-np.log((CO2[ev] / EN[ev]).div(c0, axis=0)))
    res = pd.DataFrame({"avoided": (Ehat - E).sum(axis=1), "efficiency": eff.sum(axis=1), "decarbonisation": carb.sum(axis=1)})
    res["share_efficiency"] = res.efficiency / res.avoided
    res["share_decarb"] = res.decarbonisation / res.avoided
    return res


def adequacy(df: pd.DataFrame, impact: str = "ghg", base_years=(2010, 2011, 2012), eval_years=range(2013, 2020),
             target_year: int = 2050) -> pd.Series:
    """Share of the reduction required by a LINEAR path to zero at target_year that was actually achieved
    (mean evaluation-period impact vs mean base-period impact). The path is a normative assumption."""
    b, ev = list(base_years), list(eval_years)
    E = _wide(df, impact)
    Eb, tb = E[b].mean(axis=1), np.mean(b)
    path = np.array([(target_year - t) / (target_year - tb) for t in ev])
    required = Eb * (1 - path.mean())
    achieved = Eb - E[ev].mean(axis=1)
    return achieved / required


# --------------------------------------------------------------------------- rolling out-of-sample validation
def rolling_panel(df: pd.DataFrame, impact: str = "ghg", starts=range(1990, 2007), Lb: int = 7,
                  Le: int = 4, Lo: int = 5, max_end: int = 2019, gdp: str = "gdp", estimator: str = "ols7") -> pd.DataFrame:
    """For each start year s: predictors from years s..s+Lb+Le-1, outcome = annual decline of log intensity
    over the following Lo years (uses only future data)."""
    E, Y = _wide(df, impact), _wide(df, gdp)
    method, L = ESTIMATORS[estimator]
    rows = []
    for s in starts:
        pe = s + Lb + Le - 1
        if pe + Lo > max_end:
            continue
        ev = list(range(s + Lb, pe + 1)); be = s + Lb - 1
        pred = score_wide(E, Y, method, L, be, ev)
        mean3 = score_wide(E, Y, "mean", 3, be, ev)
        yrs = list(range(s, pe + 1)); out_y = list(range(pe + 1, pe + Lo + 1))
        lnI = np.log(E / Y)
        ok = lnI[yrs + out_y].notna().all(axis=1)
        naive = pd.Series(np.nan, index=E.index); outc = naive.copy()
        t1, t2 = np.array(yrs, float), np.array(out_y, float)
        naive[ok] = -np.polyfit(t1, lnI.loc[ok, yrs].values.T, 1)[0]
        outc[ok] = -np.polyfit(t2, lnI.loc[ok, out_y].values.T, 1)[0]
        orig = measure.trend_area(df, impact, gdp, base_year=s, last_year=pe)
        rows.append(pd.DataFrame({"start": s, "outcome_end": pe + Lo, "D": pred, "D_mean3": mean3,
                                  "orig": orig, "naive_slope": naive, "outcome": outc}).rename_axis("iso_code").reset_index())
    return pd.concat(rows, ignore_index=True)


def mean_spearman(panel: pd.DataFrame, pred: str, countries=None) -> float:
    vals = []
    for _, g in panel.groupby("start"):
        if countries is not None:
            g = g[g.iso_code.isin(countries)]
        g = g[[pred, "outcome"]].dropna()
        if len(g) > 5:
            vals.append(spearmanr(g[pred], g["outcome"])[0])
    return float(np.mean(vals)) if vals else np.nan


def country_bootstrap(panel: pd.DataFrame, preds: list[str], n_boot: int = 500, seed: int = 0, level: float = 0.90):
    """Resample countries (with replacement), recompute the window-averaged Spearman."""
    rng = np.random.default_rng(seed)
    iso = panel.iso_code.unique()
    groups = {s: g.set_index("iso_code") for s, g in panel.groupby("start")}
    res = {p: [] for p in preds}
    for _ in range(n_boot):
        pick = rng.choice(iso, size=len(iso), replace=True)
        vals = {p: [] for p in preds}
        for g in groups.values():
            gg = g.reindex(pick)
            for p in preds:
                d = gg[[p, "outcome"]].dropna()
                if len(d) > 5:
                    vals[p].append(spearmanr(d[p], d["outcome"])[0])
        for p in preds:
            res[p].append(np.mean(vals[p]) if vals[p] else np.nan)
    a = (1 - level) / 2
    return pd.DataFrame({p: {"lo": np.nanquantile(v, a), "hi": np.nanquantile(v, 1 - a)} for p, v in res.items()}).T


def spearman_brown(r: float) -> float:
    return 2 * r / (1 + r)


def score_pooled(df: pd.DataFrame, impact: str, base_end: int = 2012, L_mean: int = 3, L_slope: int = 7,
                 eval_years=range(2013, 2020), gdp: str = "gdp") -> pd.Series:
    """EXPLORATORY. Low-noise baseline: mean log-intensity over the last L_mean base years, corrected for the
    lag to the base end by the cross-country MEDIAN intensity trend (pooled, hence low variance).
    The correction is the same for every country, so it fixes the level bias without changing rankings."""
    E, Y = _wide(df, impact), _wide(df, gdp)
    ev = list(eval_years); bm = list(range(base_end - L_mean + 1, base_end + 1)); bs = list(range(base_end - L_slope + 1, base_end + 1))
    ok = (E[bs + ev].notna().all(axis=1) & Y[bs + ev].notna().all(axis=1)).values
    lnI = np.log(E.loc[ok, bs].values / Y.loc[ok, bs].values); t = np.array(bs, float); tc = t - t.mean()
    slopes = (lnI - lnI.mean(axis=1, keepdims=True)) @ tc / (tc @ tc)
    shift = np.median(slopes) * (base_end - np.mean(bm))
    lnm = np.log(E.loc[ok, bm].values / Y.loc[ok, bm].values).mean(axis=1)
    I0 = np.exp(lnm + shift)
    out = np.full(len(E), np.nan)
    out[ok] = 1 - E.loc[ok, ev].values.sum(axis=1) / (I0 * Y.loc[ok, ev].values.sum(axis=1))
    return pd.Series(out, index=E.index)
