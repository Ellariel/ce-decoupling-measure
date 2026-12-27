"""Decoupling indicators from the literature, computed on period means so that they are comparable with D.
h, y = growth of impact and of GDP between the base-period mean and the evaluation-period mean.
OECD (2002); Tapio (2005); Casadio Tarabusi & Guarini (2018) D_N and D_P; Diakoulaki & Mandaraka (2007)."""
from __future__ import annotations
import numpy as np, pandas as pd


def _wide(df, col):
    return df.pivot(index="iso_code", columns="year", values=col)


def two_point(E: pd.DataFrame, Y: pd.DataFrame, base, ev) -> pd.DataFrame:
    base, ev = list(base), list(ev)
    ok = E[base + ev].notna().all(axis=1) & Y[base + ev].notna().all(axis=1)
    Eb, Ee = E.loc[ok, base].mean(axis=1), E.loc[ok, ev].mean(axis=1)
    Yb, Ye = Y.loc[ok, base].mean(axis=1), Y.loc[ok, ev].mean(axis=1)
    h, y = Ee / Eb - 1, Ye / Yb - 1
    ht, yt = np.log1p(h), np.log1p(y)
    out = pd.DataFrame(index=E.index, dtype=float)
    out["h"], out["y"] = h, y
    out["D_OECD"] = 1 - (1 + h) / (1 + y)
    out["tapio_elasticity"] = h / y
    out["D_Tapio_rank"] = 1 - h / y
    out["D_N"] = yt - ht
    out["D_P"] = np.log((2 + np.tanh(yt) - np.tanh(ht)) / (2 - np.tanh(yt) + np.tanh(ht)))
    Ib = Eb / Yb; dP = Ib * (Ye - Yb); dF = (Ee - Eb) - dP
    out["D_Diakoulaki"] = pd.Series(np.where(dP > 0, -dF / dP, (dF - dP) / dP), index=dP.index)
    return out.reindex(E.index)


def tapio_state(h: pd.Series, y: pd.Series) -> pd.Series:
    """Tapio's eight states from growth rates (h of the pressure, y of GDP); elasticity thresholds 0.8 and 1.2."""
    e = h / y; s = pd.Series("", index=h.index)
    g = y > 0
    s[g & (h < 0)] = "strong decoupling"
    s[g & (h >= 0) & (e < 0.8)] = "weak decoupling"
    s[g & (e >= 0.8) & (e <= 1.2)] = "expansive coupling"
    s[g & (h > 0) & (e > 1.2)] = "expansive negative decoupling"
    s[(~g) & (h > 0)] = "strong negative decoupling"
    s[(~g) & (h <= 0) & (e < 0.8)] = "weak negative decoupling"
    s[(~g) & (h < 0) & (e >= 0.8) & (e <= 1.2)] = "recessive coupling"
    s[(~g) & (h < 0) & (e > 1.2)] = "recessive decoupling"
    return s.where(h.notna() & y.notna())


def end_point_oecd(E, Y, start: int, end: int) -> pd.Series:
    return 1 - (E[end] / E[start]) / (Y[end] / Y[start])
