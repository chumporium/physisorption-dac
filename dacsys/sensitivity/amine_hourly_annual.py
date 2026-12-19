"""Hourly against annual-mean amine benchmark on the same energy basis (long-term energy demand, no separate sorbent
replacement), and the effect of stopping the plant below -10 C.
python -m dacsys.sensitivity.amine_hourly_annual [workers] -> results_dac/study5/amine_hourly_annual.csv"""
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import pandas as pd

from .. import results as R


def _one(site):
    from .. import climate_sites as cs
    from .. import plant
    from ..levers import Prm
    w = cs.load(site)
    p0 = Prm()
    res = plant.resources(w, p0)
    # hourly against annual on the same energy basis: the long-term demand, without sorbent
    # (the annual regression has no present-day variant); stopping below -10 C on both bases
    p = replace(p0, amine_present=False, amine_sorbent=0.0)
    h = plant.amine_hourly(w, res, p)
    a = plant.amine_annual(w, res, p)
    s = plant.amine_hourly(w, res, replace(p, amine_idle_outside=True))
    h0 = plant.amine_hourly(w, res, p0)
    s0 = plant.amine_hourly(w, res, replace(p0, amine_idle_outside=True))
    return dict(site=site, hourly=h["amine_lcoc_base"], annual=a["amine_lcoc_base"], stop_below=s["amine_lcoc_base"],
                hourly_base=h0["amine_lcoc_base"], stop_below_base=s0["amine_lcoc_base"],
                heat_hourly=h["amine_heat_GJ"], heat_annual=a["amine_heat_GJ"], elec_hourly=h["amine_elec_GJ"],
                elec_annual=a["amine_elec_GJ"], keep=h.get("amine_keep"), hours=h.get("amine_hours"),
                T_mean=a["T_mean_C"], RH_mean=a["RH_mean"])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with ProcessPoolExecutor(n) as ex:
        df = pd.DataFrame(list(ex.map(_one, R.ORDER)))
    df.to_csv(R.RES / "amine_hourly_annual.csv", index=False)
    print(df.round(3).to_string())
