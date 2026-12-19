"""Hourly key performance indicators of solid-sorbent (amine, TVSA) DAC as functions of ambient temperature and
relative humidity: specific heat and electricity demand [GJ/t CO2] and relative productivity [-].

Source: the weather-dependent process model of Jajjawi et al. (Energy Convers. Manag. 351, 2026, 121003), Figs. 5
and 8, digitised onto a 1 C x 1 % RH grid (amine_kpi_grid.csv; -10..50 C, 5..100 % RH; the region beyond the highest
plotted contour holds that contour, 4.50 MWh/t heat and 1.20 MWh/t electricity). Base: the present-day
energy demand of the process model (kpi(..., present=True)); the long-term values used by Wenzel et al. (Nat. Commun.
17, 2026, 8495; heat x 0.647, electricity x 0.646) are a sensitivity. Outside the range of the process model (below
-10 C, above 50 C, or beyond the highest plotted contour in very dry and hot air) the inputs are clipped, or, with
idle_outside, the plant is idle.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from .weather import p_sat

SCALE_HEAT, SCALE_ELEC = 0.647, 0.646
MWH_GJ = 3.6
HEAT_MAX, ELEC_MAX = 4.49, 1.19          # MWh/t unscaled, just below the highest digitised contours
_G = pd.read_csv(Path(__file__).with_name("amine_kpi_grid.csv"))
_T = np.sort(_G.T_C.unique())
_RH = np.sort(_G.RH_pct.unique())


def _interp(col):
    z = _G.pivot(index="T_C", columns="RH_pct", values=col).loc[_T, _RH].values
    return RegularGridInterpolator((_T, _RH), z, bounds_error=False, fill_value=None)


_F = {c: _interp(c) for c in ("heat_MWh", "elec_MWh", "prod")}


def _raw(T, RH):
    x = np.stack([np.clip(T, _T[0], _T[-1]).ravel(), np.clip(RH, _RH[0], _RH[-1]).ravel()], -1)
    return {c: f(x).reshape(np.shape(T)) for c, f in _F.items()}


def kpi(T_C, RH_pct, present=False):
    """Heat and electricity [GJ/t CO2] and relative productivity [-] (inputs clipped to the model range).
    present=True: the energy demand of the process model itself, without the scaling to future demand."""
    T, RH = np.asarray(T_C, float), np.asarray(RH_pct, float)
    r = _raw(T, RH)
    sh, se = (1.0, 1.0) if present else (SCALE_HEAT, SCALE_ELEC)
    return (r["heat_MWh"] * MWH_GJ * sh, r["elec_MWh"] * MWH_GJ * se,
            np.clip(r["prod"], 0.0, None))


def valid(T_C, RH_pct, idle_outside=True):
    """Hours in which the plant can run: inside the model range (or every hour if idle_outside is False)."""
    T, RH = np.asarray(T_C, float), np.asarray(RH_pct, float)
    if not idle_outside:
        return np.ones(T.shape, bool)
    r = _raw(T, RH)
    return (T >= _T[0]) & (T <= _T[-1]) & (r["heat_MWh"] < HEAT_MAX) & (r["elec_MWh"] < ELEC_MAX)


def site_weather(w):
    """Hourly temperature [C] and relative humidity [%] of a weather dict (T0, Td in K)."""
    T = w["T0"] - 273.15
    RH = 100 * np.clip(p_sat(w["Td"]) / p_sat(w["T0"]), 0, 1)
    return T, RH
