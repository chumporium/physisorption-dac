"""Chiller staging, CO2 uptake and capacity loss for the headline configurations at every site.

Variants (each changes one thing; the plant is re-optimised in its operating variables, configurations as in
vacuum_pump_cost.configs):
  base        the base model
  cop_single  one chiller for both coils at the coil-2 evaporator temperature (no staging by temperature level)
  uptake05    CO2 uptake x0.5 at every pressure and temperature (all site capacities halved, affinities kept)
  fade20      CO2 uptake x0.8 over the whole life (plant sized and run at an end-of-life capacity loss of 20 %)
The amine benchmark is the base one (unchanged by these variants).
python -m dacsys.sensitivity.uptake_and_chiller [--sites all] [--workers N] ->
results_dac/study5/uptake_and_chiller.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import pandas as pd

from .. import results as R
from .vacuum_pump_cost import configs

VARIANTS = {"base": ({}, 1.0), "cop_single": (dict(cop_single=True), 1.0), "uptake05": ({}, 0.5), "fade20": ({}, 0.8)}


def scaled(name, v):
    """Register the sorbent `name` with all CO2 site capacities times v (affinity constants kept)."""
    from .. import sorbents
    if v == 1.0:
        return name
    s = sorbents.get(name)
    new = f"{name}~u{v:g}"
    sorbents.register(replace(s, name=new, sites=tuple((q * v, a, E) for q, a, E in s.sites)))
    return new


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma, sorbents, study5
    from ..levers import Case, Prm, with_
    study5.register()
    prisma.register()
    sorbents.register(sorbents.parametric("PO:Q55_KH0.1", 0.1, 55.0, 4.0, S_N2_298=20000.0, cost=10.0, water="phob"))
    site, cfg = args
    w = cs.load(site)
    p0 = Prm()
    res = plant.resources(w, p0)
    am = plant.amine(w, res, p0)["amine_lcoc_base"]
    rows = []
    for vname, (kw, v) in VARIANTS.items():
        for name, (sorb, dry, cold, extra) in cfg.items():
            if vname == "cop_single" and cold not in ("vcr", "gax"):
                continue
            sb = scaled(sorb, v)
            case = with_(Case(site=site), sorbent=sb, drying=dry, cold=cold, **extra, **kw)
            r = plant.evaluate(case, w, plant.resources(w, case.prm) if kw else res)
            rows.append(dict(site=site, config=name, variant=vname, sorbent=sorb, drying=dry, cold=cold,
                             status=r["status"], lcoc=r.get("lcoc"), amine=am, elec_GJ=r.get("elec_GJ"),
                             elec_cold_GJ=r.get("elec_cold_GJ"), heat_GJ=r.get("heat_GJ"),
                             sorbent_kg=r.get("sorbent_kg"), T_design=r.get("T_design")))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Madrid")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cf = configs()
    sites = R.ORDER if a.sites == "all" else a.sites.split(",")
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for fu in as_completed([ex.submit(_job, (s, cf[s])) for s in sites]):
            rows += fu.result()
            print(len(rows), flush=True)
    df = pd.DataFrame(rows)
    df["ratio"] = df.lcoc / df.amine
    df.to_csv(R.RES / ("uptake_and_chiller.csv" if a.sites == "all" else "uptake_and_chiller_test.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.pivot_table(index=["site", "config"], columns="variant", values="ratio").round(2).to_string())
    print(df.groupby(["config", "variant"]).ratio.agg(["median", "min", "max", lambda x: (x < 1).sum()]).round(2))
