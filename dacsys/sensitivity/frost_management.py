"""Frost management and regenerator performance for the headline configurations.

Variants of the base model: no standby coil, twice the pressure drop of frosting coils and regenerators, 5 or 10 % of the
frosting hours lost to defrost, standby coil with both, and for freeze-out: 40 % of the ice retained in the
regenerators, twice the regenerator area, and no 3 K approach. Further variants change the freezing approach (dT_freeze),
the frost load of the coil, the defrost heat loss and the defrost temperature.
python -m dacsys.sensitivity.frost_management [--sites all] [--workers N] -> results_dac/study5/frost_management.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .. import results as R
from .vacuum_pump_cost import configs

VARIANTS = {"base": ({}, None), "nospare": (dict(coil2_spare=0.0), None), "dp2": (dict(frost_dp_factor=2.0), None),
            "down5": (dict(defrost_down=0.05), None), "down10": (dict(defrost_down=0.10), None),
            "frost_all": (dict(coil2_spare=1.0, frost_dp_factor=2.0, defrost_down=0.05), None),
            "ret04": (dict(regen_retained=0.4), None), "reg_area2": (dict(reg_area_factor=2.0), None),
            "no3K": ({}, (8.0, 20.0, None)),
            "dTfz2": (dict(dT_freeze=2.0), None), "dTfz5": (dict(dT_freeze=5.0), None),
            "frost75": (dict(frost_cap_kg_m2=0.11), None), "defloss24": (dict(defrost_loss=0.24), None),
            "Tdef15": (dict(T_defrost=288.15), None)}


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma, sorbents, study5
    from ..levers import Case, Prm, with_
    study5.register()
    prisma.register()
    sorbents.register(sorbents.parametric("PO:Q55_KH0.1", 0.1, 55.0, 4.0, S_N2_298=20000.0, cost=10.0, water="phob"))
    site, cfg = args
    w = cs.load(site)
    res = plant.resources(w, Prm())
    amine = plant.amine(w, res, Prm())["amine_lcoc_base"]
    rows = []
    for vname, (kw, dts) in VARIANTS.items():
        for name, (sorb, dry, cold, extra) in cfg.items():
            case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **extra, **kw)
            r = plant.evaluate(case, w, res, dT_list=list(dts) if dts else None)
            rows.append(dict(site=site, config=name, drying=dry, cold=cold, variant=vname, status=r["status"],
                             lcoc=r.get("lcoc"), amine=amine, dT_rec=r.get("dT_rec"), T_design=r.get("T_design"),
                             elec_fan_GJ=r.get("elec_fan_GJ"), capex_process=r.get("capex_process")))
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
    df.to_csv(R.RES / ("frost_management.csv" if a.sites == "all" else "frost_management_test.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.pivot_table(index=["site", "config"], columns="variant", values="ratio").round(2).to_string())
