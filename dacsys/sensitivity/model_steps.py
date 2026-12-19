"""Reference adsorbent from a simplified to the full model, step by step. Each step adds one group of refinements to the
previous one; the plant is re-optimised in its operating variables at each step, and the amine benchmark is computed with
the same parameters.

  S0 simplified model: equilibrium adsorption step (no mass transfer, at most 4 cycles/h), contactor heat capacity
     0.3 kJ/kg K, bare erected costs, no replacement within 25 yr, NETL vacuum-pump cost per kW, annual-mean amine
     benchmark with the long-term energy demand
  S1 + total plant cost (NETL x1.38)
  S2 + battery (15 yr) and adsorbent (10 yr) replacement
  S3 + vacuum-pump cost: larger of NETL and Seider et al.
  S4 + hourly amine benchmark
  S5 + heat capacity of the contactor tubes (1.9 kJ/kg K for 13X)
  S6 + mass transfer in 2 mm beads (LDF)
  S7 + amine benchmark with present-day energy and explicit sorbent (40 USD/t) = base model
python -m dacsys.sensitivity.model_steps [--sites all] [--workers N] -> results_dac/study5/model_steps.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .. import results as R
from .vacuum_pump_cost import configs

S0 = dict(kinetics="none", cp_contactor=0.3, f_tpc=1.0, life_batt=25.0, life_sorbent=25.0, vac_cost_model="netl",
          amine_model="annual", amine_present=False, amine_sorbent=0.0)
STEPS = [("S0 simplified model", {}),
         ("S1 total plant cost", dict(f_tpc=1.2 * 1.15)),
         ("S2 replacement", dict(life_batt=15.0, life_sorbent=10.0)),
         ("S3 vacuum-pump cost", dict(vac_cost_model="max")),
         ("S4 hourly amine", dict(amine_model="hourly")),
         ("S5 tube heat capacity", dict(cp_contactor=None)),
         ("S6 mass transfer (2 mm)", dict(kinetics="ldf")),
         ("S7 present-day amine energy and sorbent", dict(amine_present=True, amine_sorbent=40.0))]


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma, study5
    from ..levers import Case, Prm, with_
    study5.register()
    prisma.register()
    site, cfg = args
    sorb, dry, cold, extra = cfg["reference"]
    w = cs.load(site)
    kw, rows = dict(S0), []
    for name, ch in STEPS:
        kw.update(ch)
        p = Prm(**kw)
        res = plant.resources(w, p)
        am = plant.amine(w, res, p)["amine_lcoc_base"]
        r = plant.evaluate(with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **extra, **kw), w, res)
        rows.append(dict(site=site, step=name, status=r["status"], lcoc=r.get("lcoc"), amine=am,
                         heat_GJ=r.get("heat_GJ"), elec_GJ=r.get("elec_GJ"), sorbent_kg=r.get("sorbent_kg")))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Madrid")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cf = configs()
    sites = R.ORDER if a.sites == "all" else a.sites.split(",")
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(_job, [(s, cf[s]) for s in sites]) for r in rs]
    df = pd.DataFrame(rows)
    df["ratio"] = df.lcoc / df.amine
    df.to_csv(R.RES / ("model_steps.csv" if a.sites == "all" else "model_steps_test.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.pivot_table(index="site", columns="step", values="ratio").round(2).to_string())
    print(df.groupby("step", sort=False)[["ratio", "lcoc", "amine"]].median().round(2))
