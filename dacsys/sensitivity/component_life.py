"""Component replacement over the 25-year plant life (battery, adsorbent) for the headline configurations.

Variants: no replacement, the base (battery every 15 years, adsorbent every 10 years), and the adsorbent replaced every
25, 5
or 2 years. The amine benchmark is recomputed with the same battery rule; the amine_sorb
variants change its sorbent replacement (NETL Rev. 1 sorbent, 9.27 USD/kg, lifetime 2 / 1 / 0.25 yr: 20 / 40 / 160
USD/t CO2).
python -m dacsys.sensitivity.component_life [--sites all] [--workers N] -> results_dac/study5/component_life.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .. import results as R
from .vacuum_pump_cost import configs

VARIANTS = {"no_repl": dict(life_batt=25.0, life_sorbent=25.0), "base": {},
            "sorb25": dict(life_sorbent=25.0), "sorb5": dict(life_sorbent=5.0), "sorb2": dict(life_sorbent=2.0),
            "amine_sorb20": dict(amine_sorbent=20.0), "amine_sorb40": dict(amine_sorbent=40.0),
            "amine_sorb160": dict(amine_sorbent=160.0)}


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma, sorbents, study5
    from ..levers import Case, Prm, with_
    study5.register()
    prisma.register()
    sorbents.register(sorbents.parametric("PO:Q55_KH0.1", 0.1, 55.0, 4.0, S_N2_298=20000.0, cost=10.0, water="phob"))
    site, cfg = args
    w = cs.load(site)
    rows = []
    for vname, kw in VARIANTS.items():
        p = Prm(**kw)
        res = plant.resources(w, p)
        am = plant.amine(w, res, p)
        for name, (sorb, dry, cold, extra) in cfg.items():
            case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **extra, **kw)
            r = plant.evaluate(case, w, res)
            rows.append(dict(site=site, config=name, variant=vname, status=r["status"], lcoc=r.get("lcoc"),
                             amine=am["amine_lcoc_base"], capex_sorbent=r.get("capex_sorbent"),
                             batt_kWh=r.get("batt_kWh"), co2_t_per_kgs=r.get("co2_t_per_kgs")))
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
    df.to_csv(R.RES / ("component_life.csv" if a.sites == "all" else "component_life_test.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.pivot_table(index=["site", "config"], columns="variant", values="ratio").round(2).to_string())
    print(df.groupby(["config", "variant"]).ratio.agg(["median", "min", "max", lambda x: (x < 1).sum()]).round(2))
