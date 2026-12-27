# Decoupled, but is it enough? Assessing material-footprint decoupling against policy-inspired benchmarks

Code, criteria and results behind the paper in `paper/`. The score D is the OECD decoupling ratio computed on period means: D = 1 - sum_eval E / (I0 * sum_eval Y), with I0 the geometric-mean intensity of the base years 2010-12. The project adds simulation validation, calibrated intervals, and a target-adequacy check for the material footprint of 31 OECD countries.

## Run
    uv sync
    uv run pytest
    uv run jupyter lab notebooks/

Data are public downloads that go in `data/raw/`: Eurostat `env_ac_rme`, `env_ac_mfa`, `cei_srm030`, `cei_wm011`, `cei_pc030` (bulk CSV, linear 2.0 format), World Bank `API_NY.GDP.MKTP.PP.KD_DS2_EN_csv_v2_*.csv`, and the Our World in Data CO2 file (`owid-co2-data.csv`; GDP and population). Every notebook can be run top to bottom; results go to `outputs/`.

## Notebooks and where they appear in the paper
| Notebook | Content | Paper |
|---|---|---|
| `01_estimator_choice_and_calibration` | Base-intensity estimator choice, interval calibration (greenhouse-gas study) | Appendix A |
| `02_validation_and_results` | Simulation validation; footprint results with intervals and tiers; decoupling against circularity | Sections 4.1, 4.2 |
| `03_windows_and_circularity` | Evaluation-window sensitivity and window length; further circularity indicators | Sections 4.3, 4.6 |
| `04_gdp_source_and_countries` | World Bank against OWID GDP, extended windows, sensitivity without Hungary and Ireland (post hoc) | Section 4.3 |
| `05_holdout_and_components` | Holdout on disjoint years; footprint components | Section 4.5 |
| `06_literature_indicators` | OECD, Tapio, log, output-effect indicators; checks from the literature | Section 2, Appendix B |
| `07_target_adequacy` | Required against achieved intensity decline for six targets | Section 4.4 |
| `08_review_response` | Round 14: resolution curve, nine simulation conditions, tier performance, absolute decoupling with evidence, equal-window holdouts, rate scenarios, 95% intervals, exact allocation | Sections 3.3-3.5, 4.1-4.5, Appendices C-E |
| `09_exploratory_trend_area_horizon` | Exploratory, not pre-specified: trend-area score against the horizon; backtest of trend extrapolation | Section 2.1, Table 1 |
| `10_exploratory_regueiro_dong` | Exploratory, not pre-specified: footprint against DMC-based decoupling; volatility of the annual elasticity | Section 2, Table 1 |
| `11_exploratory_further_countries` | Exploratory (criteria `R16.md`): the main analysis repeated with 13 further countries from the same Eurostat table | Appendix H |

## Layout
    src/decoupling/    data.py (loaders), improved.py (score, bootstrap, tiers), comparators.py, targets.py, sim.py, measure.py
    notebooks/         the eleven notebooks above (executed)
    criteria/          criteria written before each analysis round (one file per round, see below)
    outputs/           result tables and figures, prefixed by analysis round (r5_..., r14_...)
    paper/             LaTeX source, PDF, figures, reference PDFs
    tests/             pytest

## Pre-specified criteria
Each file in `criteria/` was written before the corresponding analysis was run and not changed afterwards; deviations are recorded in the file. They were not deposited in an independent registry, so the paper calls them "pre-specified". The file number is the analysis round (rounds without a file had no criteria written in advance). Appendix G of the paper (Table 9) lists those that bear on reported conclusions.

| File | What it fixes in advance | Notebook | Paper |
|---|---|---|---|
| `R2.md` | Baseline estimator, interval coverage, placebo, holdout, reliability (greenhouse-gas study) | 01 | Appendix A |
| `R4.md` | Final design for the footprint: coverage, placebo, ranking accuracy | 02 | Section 4.1 |
| `R5.md` | Evaluation windows; further circularity indicators | 03 | Sections 4.3, 4.6 |
| `R6.md` | World Bank against OWID GDP; windows to 2024 | 04 | Section 4.3 |
| `R7.md` | Holdout on disjoint years; footprint components | 05 | Section 4.5 |
| `R8.md` | Stability without Hungary and Ireland (post hoc) | 04 | Section 4.3 |
| `R9.md` | Comparison with literature indicators (real data and simulation) | 06 | Table 1, Appendix B |
| `R10.md` | Growth neutrality, annual rates, log-log elasticity | 06 | Table 1, Table 9 |
| `R12.md` | Target adequacy for six footprint benchmarks | 07 | Section 4.4 |
| `R14.md` | Resolution, nine simulation conditions, tiers, equal-window holdouts, rate scenarios, 95% intervals | 08 | Sections 3.3-3.5, 4.1-4.5 |
| `R16.md` | Exploratory extension to 13 further countries: tier stability, noise comparability, persistence, spread | 11 | Appendix H |

## Citation
```shell
@misc{valko2026preprint,
  author = {Valko, Danila},
  title = {Decoupled, but is it enough? Assessing material-footprint decoupling against policy-inspired benchmarks},
  organization = {SSRN},
  type = {SSRN Working Paper},
  article-number = {7873618},
  year = {2026},
  month = {12},
  url = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7873618},
}
```

## Licence
The code (`src/`, `notebooks/`, `tests/`) is distributed under the MIT licence. The paper preprint in `paper/` is licensed under Creative Commons Attribution (CC BY 4.0). The input data remain under the terms of their providers (Eurostat, World Bank, Our World in Data).
