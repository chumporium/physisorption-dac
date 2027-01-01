# Limits of sub-ambient physisorption for direct air capture and adsorbent targets for ambient operation

Simulation code and input data for the manuscript

> E. Munandar, B.B. Saha, E.A. Kosasih, N. Nasruddin. Limits of sub-ambient physisorption for direct air capture and adsorbent targets for ambient operation.

The model simulates an off-grid direct air capture (DAC) plant hour by hour and calculates the levelised cost of
capture. The plant uses a physisorbent (zeolite 13X, a metal-organic framework of the PrISMa database or a model
adsorbent), an optional air dryer, and a cold source (solar GAX absorption chiller, heat pump, LNG cold or none).
Every case is compared with an amine DAC plant that uses the same energy supply at the same site.

## Contents

| Path | Content |
|---|---|
| `dacsys/plant.py` | Plant model: air treatment, adsorption, refrigeration, energy supply, cost |
| `dacsys/levers.py` | Parameters and case definition |
| `dacsys/tvsa.py` | Temperature-vacuum swing adsorption cycle (Langmuir isotherms, IAST) |
| `dacsys/kinetics.py` | Mass transfer in the contactor (linear driving force; beads and monoliths) |
| `dacsys/amine_kpi.py` | Hourly energy demand and productivity of the amine benchmark |
| `dacsys/sorbents.py`, `dacsys/prisma.py` | Adsorbent models and isotherm fits |
| `dacsys/vcr.py`, `dacsys/ars_map.py` | Heat pump and GAX chiller performance maps |
| `dacsys/energy.py`, `dacsys/weather.py`, `dacsys/climate_sites.py` | Solar supply, psychrometrics, sites and weather data |
| `dacsys/study5.py` | Main case study (all adsorbents, dryers, cold sources and sites) |
| `dacsys/mc5.py` | Monte Carlo analysis |
| `dacsys/extra_runs.py` | Robustness runs (heat-exchanger cost, weather year, LNG terminals and others) |
| `dacsys/material_sens.py`, `dacsys/param_optimum.py` | Sensitivity and optimum of the adsorbent properties |
| `dacsys/decomp.py`, `dacsys/decomp_khw.py` | Shapley analysis of the adsorbent properties |
| `dacsys/lng_scale.py` | Scale of DAC with LNG cold |
| `dacsys/kim_reconcile.py` | Stepwise comparison with Kim et al. (2025) |
| `dacsys/validate_prisma.py` | Comparison of the cycle model with the PrISMa results |
| `dacsys/water_recovery.py` | Water recovered in the freeze-out cases |
| `dacsys/results.py` | Paths and helpers for the stored results |
| `dacsys/sensitivity/` | Sensitivity and validation runs (see below) |
| `lh2sys/` | Solar GAX absorption system model (chiller model and its validation) |
| `data/openmeteo_era5/` | Hourly ERA5 weather of the 21 sites for 2018 |
| `data/openmeteo_era5_extra/` | Weather of other years and of LNG terminals |
| `data/prisma/` | PrISMa material properties and fitted isotherm parameters |
| `tests/` | Tests |

The results of all runs are attached to the release as `results_study5.zip` (unpack it to `results_dac/study5/`).

## Installation

Python 3.11 or later.

```bash
pip install -r requirements.txt
```

## Use

Run the tests:

```bash
python -m pytest tests
```

Run the case study (the number of worker processes can be changed):

```bash
python -m dacsys.study5 --workers 8 --only matrix,rq5,sens,prisma1,prisma2,prismaL,db1,db2,db3,rq5cp,water
python -m dacsys.mc5 --n 200 --workers 8
python -m dacsys.mc5 --n 200 --workers 8 --corr
python -m dacsys.extra_runs --workers 8
python -m dacsys.material_sens --workers 8
python -m dacsys.param_optimum --workers 8
python -m dacsys.decomp --workers 8 --sites all
python -m dacsys.lng_scale --workers 8
python -m dacsys.water_recovery --workers 8
python -m dacsys.kim_reconcile
python -m dacsys.validate_prisma --workers 8
```

The modules in `dacsys/sensitivity/` use the stored results of the case study and write files with the same name to
`results_dac/study5/`. They are run in the same way, for example:

```bash
python -m dacsys.sensitivity.contactor_kinetics --sites all --workers 8
```

| Module | Content |
|---|---|
| `contactor_kinetics` | Bead size, monolith, pore diffusivity and pressure drop of the contactor |
| `contactor_robustness`, `cost_and_dispersion` | Heat transfer, tube diameter, adsorbent price, isotherm error, process contingency, axial dispersion |
| `shallow_beds` | Structure cost, structure heat capacity and depth of shallow beds of 0.5 mm beads, number of cycles per year |
| `adsorbent_limits` | Adsorbent properties and contactor types for ambient operation |
| `mc_fast_contactor` | Monte Carlo analysis with 0.5 mm beads |
| `breakthrough_validation` | Comparison of the mass-transfer model with measured breakthrough curves |
| `isotherm_validation`, `mgmof74_isotherm` | Comparison of the fitted isotherms with simulated and measured data |
| `property_correlations`, `mof_regeneration` | Property correlations and regeneration conditions of the database MOFs |
| `uptake_and_chiller`, `component_life`, `vacuum_pump_cost` | CO2 uptake, chiller staging, replacement of components, vacuum-pump cost |
| `frost_management`, `heat_exchanger_design`, `free_heat_exchangers` | Frost, heat-exchanger geometry and cost |
| `cooling_demand`, `mass_balance` | Cooling demand by source; CO2, N2 and H2O balances |
| `lng_matching`, `lng_temperature_duty` | Use of the LNG cold over the year and temperature-duty curves |
| `amine_variants`, `amine_hourly_annual` | Energy, capital and sorbent cost of the amine benchmark |
| `model_steps` | Effect of each part of the model on the result of the reference adsorbent |

`isotherm_validation` also needs the supplementary file `Data S1.xlsx` of Kim et al. (2025) in `data/kim2025/`.

The complete study takes several days on a workstation. Finished cases are stored and skipped when a run is repeated.

## Data sources

- Weather: ERA5 reanalysis (Hersbach et al., 2020), retrieved through the Open-Meteo archive.
- Adsorbent properties: PrISMa platform (Charalambous et al., 2024), Zenodo record 11244258.
- Isotherm of zeolite 13X: fitted to the data of Kim et al. (2025).
- Isotherm of Mg-MOF-74: Mason et al. (2011).
- Amine benchmark: energy demand and productivity digitised from the process model of Jajjawi et al. (2026); long-term
  demand from Wenzel et al. (2026).
- Breakthrough curves: digitised from Wilson (2020, 2022).

## Licence

The code is released under the MIT License (see `LICENSE`). The results in `results_study5.zip` are released under the
Creative Commons Attribution 4.0 International licence (CC BY 4.0).

The input data come from third parties and keep their own terms:

- `data/prisma/Material_Properties` and `data/prisma/Flags`: PrISMa data set, CC BY 4.0
  (https://doi.org/10.5281/zenodo.11244258).
- `dacsys/amine_kpi_grid.csv`: digitised from Jajjawi et al. (2026), CC BY 4.0
  (https://doi.org/10.1016/j.enconman.2025.121003).
- `data/openmeteo_era5` and `data/openmeteo_era5_extra`: weather data by Open-Meteo.com, CC BY 4.0, based on the ERA5
  reanalysis of the Copernicus Climate Change Service.

## Contact

N. Nasruddin, Research Group of Energy and Environment, Department of Mechanical Engineering, Universitas Indonesia (nasruddin@eng.ui.ac.id)
