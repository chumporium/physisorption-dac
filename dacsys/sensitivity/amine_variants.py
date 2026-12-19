"""Variants of the amine benchmark, amine LCOC per site.

Base: present-day energy demand of the Jajjawi et al. process model, capital 1000 USD per t/yr, O&M 5 %, explicit sorbent
replacement 40 USD/t (NETL Rev. 1). Variants:
  longterm        energy scaled to the long-term (2050) demand of Wenzel et al. (heat x0.647, elec x0.646), sorbent
                  within the O&M share
  future_sorb40   long-term energy with the explicit sorbent
  sorb20, sorb160 sorbent 20 and 160 USD/t (NETL lifetimes 2 and 0.25 yr)
  foak            first-of-a-kind: capital 1500 (1130-3000) USD per t/yr, O&M 4 % excluding sorbent, sorbent 180 USD/t
                  (IEAGHG 2021-05 Table 13; NETL 2022 Case 0B)
  present_full    capital 1500 (1130-3000), O&M 4 %, sorbent 40
The physisorption LCOC does not change; the relative cost of any stored case is its LCOC over the amine LCOC here.
python -m dacsys.sensitivity.amine_variants [--sites all] [--workers N] -> results_dac/study5/amine_variants.csv"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .. import results as R

VARIANTS = {"base": {}, "longterm": dict(amine_present=False, amine_sorbent=0.0),
            "future_sorb40": dict(amine_present=False),
            "sorb20": dict(amine_sorbent=20.0), "sorb160": dict(amine_sorbent=160.0),
            "foak": dict(amine_capex=(1130.0, 1500.0, 3000.0), amine_om=(0.04, 0.04, 0.04), amine_sorbent=180.0),
            "present_full": dict(amine_capex=(1130.0, 1500.0, 3000.0), amine_om=(0.04, 0.04, 0.04))}


def _job(args):
    from .. import climate_sites as cs
    from .. import plant
    from ..levers import Prm
    site, variants = args
    w = cs.load(site)
    res = plant.resources(w, Prm())
    rows = []
    for vname, kw in variants.items():
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()}
        p = Prm(**kw)
        a = plant.amine(w, res, p)
        rows.append(dict(site=site, variant=vname, amine=a["amine_lcoc_base"], amine_lo=a["amine_lcoc_lo"],
                         amine_hi=a["amine_lcoc_hi"], heat_GJ=a.get("amine_heat_GJ"), elec_GJ=a.get("amine_elec_GJ"),
                         plant_cost=a.get("amine_plant_cost"), energy_cost=a.get("amine_energy_cost")))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Madrid")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    v = dict(VARIANTS, **(json.loads(a.extra) if a.extra else {}))
    sites = R.ORDER if a.sites == "all" else a.sites.split(",")
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(_job, [(s, v) for s in sites]) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(R.RES / ("amine_variants.csv" if a.sites == "all" else "amine_variants_test.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.pivot_table(index="site", columns="variant", values="amine").round(0).to_string())
    print(df.groupby("variant")[["amine", "heat_GJ", "elec_GJ"]].median().round(2))
