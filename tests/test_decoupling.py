import numpy as np
import pandas as pd
import pytest

from decoupling import data, measure, sim


def panel(gdp_growth=0.02, int_decline=0.0, years=range(2010, 2020), n=1):
    rows = []
    for c in range(n):
        for i, y in enumerate(years):
            Y = 100 * (1 + gdp_growth) ** i
            E = 0.5 * Y * (1 - int_decline) ** i
            rows.append((f"C{c}", y, Y, 1.0, E))
    return pd.DataFrame(rows, columns=["iso_code", "year", "gdp", "population", "e"])


def test_constant_intensity_gives_zero():
    r = measure.decoupling_score(panel(0.03, 0.0), "e")
    assert r.D.iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_known_value_and_identity():
    df = panel(0.02, 0.05)
    r = measure.decoupling_score(df, "e")
    # closed form with one base year equivalent: D = 1 - sum E / (I0 sum Y)
    base, ev = [2010, 2011, 2012], list(range(2013, 2020))
    d = df.set_index("year")
    I0 = d.loc[base, "e"].sum() / d.loc[base, "gdp"].sum()
    assert r.D.iloc[0] == pytest.approx(1 - d.loc[ev, "e"].sum() / (I0 * d.loc[ev, "gdp"].sum()))
    assert r.D.iloc[0] > 0
    assert r.avoided.iloc[0] == pytest.approx(r.D.iloc[0] * (I0 * d.loc[ev, "gdp"]).sum())


def test_scale_invariance():
    a = measure.decoupling_score(panel(0.02, 0.03), "e").D
    df = panel(0.02, 0.03); df["e"] *= 1000; df["gdp"] *= 7
    assert measure.decoupling_score(df, "e").D.iloc[0] == pytest.approx(a.iloc[0])


def test_missing_data_gives_nan():
    df = panel(); df.loc[df.year == 2015, "e"] = np.nan
    assert measure.decoupling_score(df, "e").D.isna().all()


def test_jackknife_brackets_point_estimate_for_smooth_data():
    df = panel(0.02, 0.04)
    r = measure.decoupling_score(df, "e").D.iloc[0]
    j = measure.jackknife_bounds(df, "e")
    assert j.D_min.iloc[0] <= r <= j.D_max.iloc[0]


def test_simulation_truth_is_recovered_without_noise():
    df, truth = sim.simulate_panel(n=20, noise=0.0, seed=1)
    est = measure.decoupling_score(df, "e").D
    assert np.abs(est - truth).max() < 1e-9


def test_trend_area_depends_on_horizon():
    df = panel(0.02, 0.04)
    a = measure.trend_area(df, "e", horizon=2019).iloc[0]
    b = measure.trend_area(df, "e", horizon=2030).iloc[0]
    assert b > 2 * a  # grows with the (arbitrary) horizon


def test_material_loader_sums_raw_material_types(tmp_path, monkeypatch):
    csv = ("Entity,Code,Year,Biomass,Fossil fuels,Metal ores,Non-metallic minerals\n"
           "Germany,DEU,2015,2,3,1,4\nGermany,DEU,2016,2,3,1,\nWorld,OWID_WRL,2015,1,1,1,1\n")
    monkeypatch.setattr(data, "RAW", tmp_path)
    (tmp_path / "owid-domestic-material-consumption-per-capita.csv").write_text(csv)
    (tmp_path / "owid-material-footprint-per-capita.csv").write_text(csv)
    pop = pd.DataFrame({"iso_code": ["DEU", "DEU"], "year": [2015, 2016], "population": [10.0, 10.0]})
    out = data.load_material(pop)
    assert set(out) == {"dmc", "mf"}
    assert out["dmc"].dmc.tolist() == [100.0]  # (2+3+1+4) t/cap * 10 people; 2016 dropped (incomplete)


# ---------------------------------------------------------------- improved module
from decoupling import improved


def test_vectorised_ols_matches_polyfit():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(5, 7)); t = np.arange(2006., 2013.)
    exp = np.array([np.polyval(np.polyfit(t, r, 1), t[-1]) for r in y])
    assert np.allclose(improved.end_value_matrix(y, t, "ols"), exp)


def test_improved_equals_truth_without_noise_and_linear_trend():
    df = panel(0.02, 0.04, years=range(2000, 2020))
    d = improved.score(df, "e", "ols7").iloc[0]
    I0 = df.set_index("year").loc[2012, "e"] / df.set_index("year").loc[2012, "gdp"]
    w = df[df.year.between(2013, 2019)]
    assert d == pytest.approx(1 - w.e.sum() / (I0 * w.gdp.sum()))


def test_additional_score_zero_for_constant_trend():
    df = panel(0.02, 0.04, years=range(2000, 2020))
    assert improved.additional_score(df, "e").iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_additional_score_positive_when_decline_accelerates():
    df = panel(0.02, 0.02, years=range(2000, 2020))
    df.loc[df.year > 2012, "e"] *= np.exp(-0.03 * (df.year[df.year > 2012] - 2012))
    assert improved.additional_score(df, "e").iloc[0] > 0.02


def test_lmdi_components_sum_to_avoided():
    rng = np.random.default_rng(1)
    rows = []
    for c in ("A", "B"):
        for y in range(2005, 2020):
            Y = 100 * 1.02 ** (y - 2005); en = 50 * (0.99 ** (y - 2005)) * rng.uniform(.98, 1.02)
            rows.append((c, y, Y, en, en * 0.4 * (0.985 ** (y - 2005)) * rng.uniform(.98, 1.02)))
    df = pd.DataFrame(rows, columns=["iso_code", "year", "gdp", "primary_energy_consumption", "co2"])
    r = improved.kaya_lmdi(df)
    assert np.allclose(r.efficiency + r.decarbonisation, r.avoided)
    ref = measure.decoupling_score(df.assign(population=1.0), "co2").avoided
    assert np.allclose(r.avoided, ref)


def test_adequacy_is_one_on_the_linear_path():
    rows = []
    for y in range(2005, 2020):
        rows.append(("A", y, 100.0, max(0.0, 100 * (2050 - y) / (2050 - 2011))))
    df = pd.DataFrame(rows, columns=["iso_code", "year", "gdp", "ghg"])
    assert improved.adequacy(df, "ghg").iloc[0] == pytest.approx(1.0, rel=1e-6)


def test_bootstrap_interval_contains_point_for_smooth_series_and_shapes():
    df, _, _ = sim.simulate_panel2(n=6, noise=0.01, seed=3)
    out, boots = improved.bootstrap_D(df, "e", "ols7", n_boot=100)
    assert boots.shape == (6, 100)
    assert ((out.lo - 0.05 <= out.D) & (out.D <= out.hi + 0.05)).all()


def test_rolling_panel_has_expected_columns():
    rows = []
    rng = np.random.default_rng(2)
    for c in "ABCDEFGH":
        for y in range(1990, 2020):
            Y = 100 * 1.02 ** (y - 1990); rows.append((c, y, Y, 0.5 * Y * rng.uniform(.97, 1.03)))
    df = pd.DataFrame(rows, columns=["iso_code", "year", "gdp", "ghg"])
    p = improved.rolling_panel(df, starts=range(1990, 1996))
    assert {"D", "D_mean3", "orig", "naive_slope", "outcome", "start"} <= set(p.columns) and len(p) > 0


def test_material_loader_drops_implausible_zeros(tmp_path, monkeypatch):
    csv = "Entity,Code,Year,Total\nJapan,JPN,2015,0.0\nJapan,JPN,2016,0.1\nGermany,DEU,2015,13.0\n"
    monkeypatch.setattr(data, "RAW", tmp_path)
    (tmp_path / "owid-domestic-material-consumption-per-capita.csv").write_text(csv)
    (tmp_path / "owid-material-footprint-per-capita.csv").write_text(csv)
    pop = pd.DataFrame({"iso_code": ["JPN", "JPN", "DEU"], "year": [2015, 2016, 2015], "population": [1.0, 1.0, 1.0]})
    out = data.load_material(pop)["dmc"]
    assert out.iso_code.tolist() == ["DEU"]


def test_eurostat_loader_uses_code_columns_not_label_columns(tmp_path, monkeypatch):
    csv = ("STRUCTURE,freq,Time frequency,unit,geo,Geopolitical entity (reporting),TIME_PERIOD,Time,OBS_VALUE,Observation value\n"
           "dataflow,A,Annual,PC,AT,Austria,2012,,8.0,\ndataflow,A,Annual,PC,AT,Austria,2019,,11.5,\n"
           "dataflow,A,Annual,PC,EU27_2020,European Union,2019,,11.0,\n")
    monkeypatch.setattr(data, "RAW", tmp_path); (tmp_path / "eurostat-cmu.csv").write_text(csv)
    out = data.load_eurostat_cmu()
    assert out.iso_code.tolist() == ["AUT", "AUT"] and out.year.tolist() == [2012, 2019] and out.cmu.tolist() == [8.0, 11.5]


def test_eurostat_material_loader(tmp_path, monkeypatch):
    cols = "unit,material,indic_env,geo,TIME_PERIOD,OBS_VALUE\n"
    (tmp_path / "env_ac_rme_linear_2_0.csv").write_text(cols + "THS_T,TOTAL,RMC,DE,2015,1000\nTHS_T,TOTAL,RMC,EL,2015,500\nTHS_T,MF1,RMC,DE,2015,9\nT_HAB,TOTAL,RMC,DE,2015,17\nTHS_T,TOTAL,RMC,CN,2015,7\n")
    (tmp_path / "env_ac_mfa_linear_2_0.csv").write_text(cols + "THS_T,TOTAL,DMC,UK,2015,300\nTHS_T,TOTAL,DE,UK,2015,1\nTHS_T,TOTAL,DMC,EU27_2020,2015,9\n")
    monkeypatch.setattr(data, "RAW", tmp_path)
    out = data.load_eurostat_material()
    assert sorted(out["rmc"].iso_code) == ["DEU", "GRC"] and out["rmc"].rmc.tolist() == [1_000_000.0, 500_000.0]
    assert out["dmc_es"].iso_code.tolist() == ["GBR"] and out["dmc_es"].dmc_es.tolist() == [300_000.0]


def test_cmu_loader_accepts_bulk_filename(tmp_path, monkeypatch):
    csv = "geo,TIME_PERIOD,OBS_VALUE\nAT,2012,8.0\nAT,2019,11.5\n"
    monkeypatch.setattr(data, "RAW", tmp_path); (tmp_path / "cei_srm030_linear_2_0.csv").write_text(csv)
    assert data.load_eurostat_cmu().cmu.tolist() == [8.0, 11.5]


def test_simulate_panel2_handles_short_window_and_shock_year():
    noisy, clean, meta = sim.simulate_panel2(n=5, years=range(2010, 2020), seed=1, shock_year=2012, shock_prob=1.0)
    c = clean.pivot(index="iso_code", columns="year", values="gdp")
    assert ((c[2012] / c[2011]) < (c[2011] / c[2010])).all()    # the shock lowers 2012 growth in every country
    n2, c2, _ = sim.simulate_panel2(n=3, years=range(2010, 2020), seed=1)   # default shock year 2009 not in window: must not crash
    assert len(n2) == 30


def test_new_eurostat_loaders():
    from decoupling import data
    rec, rp = data.load_recycling(), data.load_resource_productivity()
    if rec is None or rp is None:
        import pytest; pytest.skip("cei files absent")
    assert rec.recycling.between(0, 100).all() and rec.year.min() <= 2005
    assert (rp.resprod > 0).all() and rp.iso_code.nunique() > 20
    assert rec.duplicated(["iso_code", "year"]).sum() == 0


def test_worldbank_loader(tmp_path, monkeypatch):
    from decoupling import data
    f = tmp_path / "API_NY.GDP.MKTP.PP.KD_DS2_en_csv_v2_1.csv"
    f.write_text('"Data Source","WDI"\n\n"Last Updated Date","2026"\n\n'
                 '"Country Name","Country Code","Indicator Name","Indicator Code","2022","2023",\n'
                 '"Germany","DEU","GDP","NY.GDP.MKTP.PP.KD","100","102",\n"World","WLD","GDP","x","1","2",\n')
    monkeypatch.setattr(data, "RAW", tmp_path)
    out = data.load_worldbank_gdp()
    assert set(out.iso_code) == {"DEU"} and out.year.max() == 2023 and len(out) == 2


def test_rme_detail_identity():
    from decoupling import data
    d = data.load_rme_detail()
    if d is None:
        import pytest; pytest.skip("env_ac_rme absent")
    g = d.dropna(subset=["rmc_total", "rmc_MF1", "rmc_MF2", "rmc_MF3", "rmc_MF4"])
    assert len(g) > 100
    assert ((g[["rmc_MF1", "rmc_MF2", "rmc_MF3", "rmc_MF4"]].sum(axis=1) / g.rmc_total - 1).abs() < 0.02).mean() > 0.9

    assert ((g.rmi - g.rme_exp) / g.rmc_total - 1).abs().max() < 0.01


def test_comparators_identities():
    import numpy as np, pandas as pd
    from decoupling import comparators as cp
    yrs = list(range(2010, 2020)); idx = ["A", "B"]
    Y = pd.DataFrame([[100 * 1.02 ** i for i in range(10)], [100 * 1.01 ** i for i in range(10)]], index=idx, columns=yrs)
    E = Y * pd.DataFrame([[0.5 * 0.97 ** i for i in range(10)], [0.5 * 1.0 ** i for i in range(10)]], index=idx, columns=yrs)
    r = cp.two_point(E, Y, [2010, 2011, 2012], range(2013, 2020))
    assert np.allclose(r.D_OECD, 1 - (1 + r.h) / (1 + r.y)) and np.allclose(r.D_Tapio_rank, 1 - r.tapio_elasticity)
    assert np.allclose(r.D_N, -np.log(1 - r.D_OECD))
    assert r.loc["B", "D_OECD"] < r.loc["A", "D_OECD"] and abs(r.loc["B", "D_OECD"]) < 0.05
    st = cp.tapio_state(r.h, r.y); assert st["A"] in ("strong decoupling", "weak decoupling")
    assert (r.D_Diakoulaki.dropna().between(-5, 5)).all()


def test_required_rate_reaches_target():
    import numpy as np
    from decoupling import targets as tg
    f0, fH, n, g = 12.0, 8.0, 22, 0.01
    r = tg.required_rate(f0, fH, n, g)
    assert abs(f0 * ((1 - r) * (1 + g)) ** n - fH) < 1e-9
    assert tg.required_rate(f0, f0, 10, 0.0) == 0.0 and tg.required_rate(8, 12, 10, 0.0) < 0


def test_achieved_and_required_rates_use_the_same_convention():
    from decoupling import targets as tg
    D, n = 0.10, 5
    r = tg.achieved_rate(D, n)
    assert abs((1 - r) ** n - (1 - D)) < 1e-12          # intensity falls to (1 - D) of the base after n years
    f0, g = 10.0, 0.0
    fH = f0 * (1 - r) ** n                              # a target exactly equal to the achieved path
    assert abs(tg.required_rate(f0, fH, n, g) - r) < 1e-12
