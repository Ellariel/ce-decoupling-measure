"""Data loaders. Everything is cached under data/raw so downloads happen once."""
from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
UA = {"User-Agent": "Our World In Data data fetch/1.0"}

OWID_CO2_URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
OWID_GRAPHER = "https://ourworldindata.org/grapher/{slug}.csv?v=1&csvType=full&useColumnShortNames=false"
EUROSTAT_CMU = ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
                "cei_srm030?format=SDMX-CSV&compressed=false")

OECD = ("AUS AUT BEL CAN CHL COL CRI CZE DNK EST FIN FRA DEU GRC HUN ISL IRL ISR ITA JPN KOR "
        "LVA LTU LUX MEX NLD NZL NOR POL PRT SVK SVN ESP SWE CHE TUR GBR USA").split()


def _fetch(url: str, name: str, headers: dict | None = None, refresh: bool = False) -> Path | None:
    """Download url to data/raw/name (cached). Returns None if the download fails."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / name
    if path.exists() and not refresh:
        return path
    try:
        r = requests.get(url, headers=headers, timeout=120)
        r.raise_for_status()
    except Exception as exc:  # network blocked, 404, ...
        print(f"[data] could not download {name}: {type(exc).__name__}: {str(exc)[:100]}")
        return None
    path.write_bytes(r.content)
    return path


def load_owid_co2(countries=OECD) -> pd.DataFrame:
    """GDP (2011 int-$ PPP), population, territorial GHG (excl. LULUCF, MtCO2e),
    territorial CO2 and consumption-based CO2 (Mt)."""
    p = _fetch(OWID_CO2_URL, "owid-co2-data.csv")
    if p is None:
        raise RuntimeError("OWID CO2 dataset unavailable; place owid-co2-data.csv in data/raw/")
    d = pd.read_csv(p)
    d = d[d.iso_code.isin(countries)]
    d = d.rename(columns={"total_ghg_excluding_lucf": "ghg", "consumption_co2": "co2_cons"})
    return d[["iso_code", "country", "year", "gdp", "population", "ghg", "co2", "co2_cons", "primary_energy_consumption"]].reset_index(drop=True)


def _load_grapher(slug: str, fname: str, countries=OECD) -> pd.DataFrame | None:
    p = _fetch(OWID_GRAPHER.format(slug=slug), fname, headers=UA)
    if p is None:
        return None
    d = pd.read_csv(p)
    d = d.rename(columns={"Code": "iso_code", "Year": "year"})
    value_cols = [c for c in d.columns if c not in ("Entity", "iso_code", "year")]
    # OWID gives one column per raw-material type; the total is their sum.
    d["tonnes_pc"] = d[value_cols].sum(axis=1, min_count=len(value_cols))
    # Implausible values are missing data reported as ~0 (OWID/UNEP report Japan and New Zealand DMC as 0.00-0.8 t/cap
    # in every year, while the lowest genuine OECD value is about 7 t/cap). Treat < 1 t/cap as missing.
    d.loc[d.tonnes_pc < 1.0, "tonnes_pc"] = float("nan")
    d = d[d.iso_code.isin(countries)][["iso_code", "year", "tonnes_pc"]].dropna()
    return d


def load_material(population: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Domestic material consumption (DMC) and material footprint (MF), in tonnes.
    Returns {} if the downloads fail (e.g. blocked network)."""
    out = {}
    for key, slug in {"dmc": "domestic-material-consumption-per-capita",
                      "mf": "material-footprint-per-capita"}.items():
        d = _load_grapher(slug, f"owid-{slug}.csv")
        if d is None:
            continue
        if d.empty:
            print(f"[data] {slug}: no OECD countries in the downloaded file (only regional aggregates?); series skipped")
            continue
        d = d.merge(population[["iso_code", "year", "population"]], on=["iso_code", "year"], how="left")
        d[key] = d.tonnes_pc * d.population
        out[key] = d[["iso_code", "year", key]]
    return out


def load_eurostat_cmu() -> pd.DataFrame | None:
    """Circular material use rate (%), EU only. Optional convergent-validity benchmark."""
    local = [f for f in ("eurostat-cmu.csv", "cei_srm030_linear_2_0.csv") if (RAW / f).exists()]
    p = RAW / local[0] if local else _fetch(EUROSTAT_CMU, "eurostat-cmu.csv")
    if p is None:
        return None
    try:
        d = pd.read_csv(p)
        # Eurostat's CSV also carries label columns ("Time frequency", "Geopolitical entity (reporting)"):
        # take the exact code columns, falling back to prefix matching only if they are absent.
        pick = lambda exact, prefix: exact if exact in d.columns else next(c for c in d.columns if c.upper().startswith(prefix))
        geo, t, v = pick("geo", "GEO"), pick("TIME_PERIOD", "TIME_PERIOD"), pick("OBS_VALUE", "OBS_VALUE")
        d = d.rename(columns={geo: "geo", t: "year", v: "cmu"})[["geo", "year", "cmu"]]
        iso2 = {"AT": "AUT", "BE": "BEL", "CZ": "CZE", "DK": "DNK", "EE": "EST", "FI": "FIN", "FR": "FRA",
                "DE": "DEU", "EL": "GRC", "HU": "HUN", "IE": "IRL", "IT": "ITA", "LV": "LVA", "LT": "LTU",
                "LU": "LUX", "NL": "NLD", "PL": "POL", "PT": "PRT", "SK": "SVK", "SI": "SVN", "ES": "ESP",
                "SE": "SWE"}
        d["iso_code"] = d.geo.map(iso2)
        d["year"] = pd.to_numeric(d["year"], errors="coerce"); d["cmu"] = pd.to_numeric(d["cmu"], errors="coerce")
        return d.dropna(subset=["iso_code", "year", "cmu"]).astype({"year": int})[["iso_code", "year", "cmu"]]
    except Exception as exc:
        print(f"[data] could not parse Eurostat CMU file: {exc}")
        return None


def panel(co2: pd.DataFrame, extra: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Wide-by-column country-year panel with GDP, population and every impact."""
    d = co2.copy()
    for df in (extra or {}).values():
        d = d.merge(df, on=["iso_code", "year"], how="left")
    return d


# Eurostat geo codes -> ISO3 for the OECD members that Eurostat reports on
ES2ISO = {"AT": "AUT", "BE": "BEL", "CZ": "CZE", "DE": "DEU", "DK": "DNK", "EE": "EST", "EL": "GRC", "ES": "ESP",
          "FI": "FIN", "FR": "FRA", "HU": "HUN", "IE": "IRL", "IT": "ITA", "LT": "LTU", "LU": "LUX", "LV": "LVA",
          "NL": "NLD", "PL": "POL", "PT": "PRT", "SE": "SWE", "SI": "SVN", "SK": "SVK", "NO": "NOR", "CH": "CHE",
          "IS": "ISL", "TR": "TUR", "UK": "GBR", "US": "USA", "JP": "JPN", "KR": "KOR", "MX": "MEX", "CA": "CAN",
          "AU": "AUS",
          # countries outside the 31-country sample that Eurostat also reports (used in the exploratory extension)
          "BG": "BGR", "HR": "HRV", "CY": "CYP", "MT": "MLT", "RO": "ROU", "AR": "ARG", "BR": "BRA", "CN": "CHN",
          "ID": "IDN", "IN": "IND", "RU": "RUS", "SA": "SAU", "ZA": "ZAF"}
EXTRA = "BGR HRV CYP MLT ROU ARG BRA CHN IDN IND RUS SAU ZAF".split()


def _bulk(pattern: str) -> Path | None:
    hits = sorted(RAW.glob(pattern))
    return hits[0] if hits else None


def load_eurostat_material(countries=OECD) -> dict[str, pd.DataFrame]:
    """Country-level material series from Eurostat bulk downloads placed in data/raw/ (no auto-download: the files are large):
      env_ac_rme*.csv -> 'rmc'    raw material consumption = MATERIAL FOOTPRINT, tonnes (31 OECD countries, 2010-)
      env_ac_mfa*.csv -> 'dmc_es' domestic material consumption, tonnes (EU/EFTA/Turkey members of the OECD, 1990-)
    Returns {} entries only for files that exist."""
    out = {}
    p = _bulk("env_ac_rme*.csv")
    if p is not None:
        d = pd.read_csv(p, usecols=["unit", "material", "indic_env", "geo", "TIME_PERIOD", "OBS_VALUE"], low_memory=False)
        d = d[(d.indic_env == "RMC") & (d.unit == "THS_T") & (d.material == "TOTAL")]
        out["rmc"] = _es_tidy(d, "rmc", countries)
    p = _bulk("env_ac_mfa*.csv")
    if p is not None:
        parts = []
        for ch in pd.read_csv(p, usecols=["unit", "material", "indic_env", "geo", "TIME_PERIOD", "OBS_VALUE"],
                              chunksize=200_000, low_memory=False):
            parts.append(ch[(ch.indic_env == "DMC") & (ch.unit == "THS_T") & (ch.material == "TOTAL")])
        out["dmc_es"] = _es_tidy(pd.concat(parts), "dmc_es", countries)
    if not out:
        print("[data] no Eurostat env_ac_rme / env_ac_mfa files in data/raw; Eurostat material series skipped")
    return out


def _es_tidy(d: pd.DataFrame, name: str, countries) -> pd.DataFrame:
    d = d.assign(iso_code=d.geo.map(ES2ISO)).dropna(subset=["iso_code", "OBS_VALUE"])
    d = d[d.iso_code.isin(countries)]
    d[name] = pd.to_numeric(d.OBS_VALUE, errors="coerce") * 1000.0      # thousand tonnes -> tonnes
    return d.rename(columns={"TIME_PERIOD": "year"})[["iso_code", "year", name]].astype({"year": int}).drop_duplicates(["iso_code", "year"])


def _es_simple(pattern: str, name: str, filt: dict, countries=OECD) -> pd.DataFrame | None:
    p = _bulk(pattern)
    if p is None:
        return None
    d = pd.read_csv(p, low_memory=False)
    for col, val in filt.items():
        d = d[d[col] == val]
    d = d.assign(iso_code=d.geo.map(ES2ISO)); d = d[d.iso_code.isin(countries)]
    d[name] = pd.to_numeric(d.OBS_VALUE, errors="coerce")
    d = d.rename(columns={"TIME_PERIOD": "year"}).dropna(subset=[name])
    return d[["iso_code", "year", name]].astype({"year": int}).drop_duplicates(["iso_code", "year"])


def load_recycling() -> pd.DataFrame | None:
    """Recycling rate of municipal waste (%), Eurostat cei_wm011 (unit PC). Returns columns iso_code, year, recycling."""
    return _es_simple("cei_wm011*.csv", "recycling", {"unit": "PC"})


def load_resource_productivity(unit: str = "PPS_KG") -> pd.DataFrame | None:
    """Resource productivity (GDP per kg of domestic material consumption), Eurostat cei_pc030.
    unit: PPS_KG (purchasing power standard per kg, default), EUR_KG_CLV15 or I00 (index 2000=100)."""
    return _es_simple("cei_pc030*.csv", "resprod", {"unit": unit})


def load_worldbank_gdp(countries=OECD) -> pd.DataFrame | None:
    """GDP, PPP (constant international $), from the World Bank bulk CSV placed in data/raw/
    (file name API_NY.GDP.MKTP.PP.KD*.csv; the zip from the indicator page contains it). Returns iso_code, year, gdp_wb."""
    p = _bulk("API_NY.GDP.MKTP.PP.KD*.csv")
    if p is None:
        return None
    d = pd.read_csv(p, skiprows=4)
    yrs = [c for c in d.columns if str(c).strip().isdigit()]
    d = d[d["Country Code"].isin(countries)].melt(id_vars="Country Code", value_vars=yrs, var_name="year", value_name="gdp_wb")
    d = d.rename(columns={"Country Code": "iso_code"}); d["year"] = d.year.astype(int)
    return d.dropna(subset=["gdp_wb"])[["iso_code", "year", "gdp_wb"]]


def load_rme_detail(countries=OECD) -> pd.DataFrame | None:
    """Eurostat env_ac_rme detail, tonnes, wide by year: rmc_MF1..MF4 (biomass, metal ores, non-metallic minerals, fossil energy
    materials), rmc (total), de (domestic extraction, total), rmi (imports in raw material equivalents), rme_exp (exports)."""
    p = _bulk("env_ac_rme*.csv")
    if p is None:
        return None
    d = pd.read_csv(p, usecols=["unit", "material", "indic_env", "geo", "TIME_PERIOD", "OBS_VALUE"], low_memory=False)
    d = d[d.unit == "THS_T"]; d["iso_code"] = d.geo.map(ES2ISO); d = d[d.iso_code.isin(countries)]
    d["v"] = pd.to_numeric(d.OBS_VALUE, errors="coerce") * 1000.0
    rmc = d[d.indic_env == "RMC"].assign(k=lambda x: "rmc_" + x.material.where(x.material != "TOTAL", "tot"))
    oth = d[(d.indic_env.isin(["DE", "RMI", "EXP_RME"])) & (d.material == "TOTAL")].assign(
        k=lambda x: x.indic_env.map({"DE": "de", "RMI": "rmi", "EXP_RME": "rme_exp"}))
    both = pd.concat([rmc, oth]).rename(columns={"TIME_PERIOD": "year"})
    w = both.pivot_table(index=["iso_code", "year"], columns="k", values="v", aggfunc="first").reset_index()
    return w.astype({"year": int}).rename(columns={"rmc_tot": "rmc_total"})
