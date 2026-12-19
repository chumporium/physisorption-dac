"""Vacuum-pump cost at the desorption pressure (Seider, by suction volume flow) against the NETL cost per kW.
python -m dacsys.sensitivity.vacuum_pump_cost [--sites all|Madrid,...] [--workers N] ->
results_dac/study5/vacuum_pump_cost.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .. import results as R

VARIANTS = {"netl": dict(vac_cost_model="netl", p_des_opt=(0.01, 0.03, 0.1)), "seider": dict(vac_cost_model="seider"),
            "seider_02": dict(vac_cost_model="seider", p_des_opt=(0.01, 0.03, 0.1, 0.2)),
            "seider_1e4": dict(vac_cost_model="seider", vac_plant_tpy=1e4, p_des_opt=(0.01, 0.03, 0.1, 0.2)),
            "seider_1e6": dict(vac_cost_model="seider", vac_plant_tpy=1e6, p_des_opt=(0.01, 0.03, 0.1, 0.2)),
            "netl_02": dict(vac_cost_model="netl", p_des_opt=(0.01, 0.03, 0.1, 0.2)),
            "abs": dict(vac_cost_model="seider_abs", p_des_opt=(0.01, 0.03, 0.1, 0.2)),
            "abs_1e4": dict(vac_cost_model="seider_abs", vac_plant_tpy=1e4, p_des_opt=(0.01, 0.03, 0.1, 0.2)),
            "abs_1e6": dict(vac_cost_model="seider_abs", vac_plant_tpy=1e6, p_des_opt=(0.01, 0.03, 0.1, 0.2)),
            "max": dict(vac_cost_model="max"), "max_02": dict(vac_cost_model="max", p_des_opt=(0.01, 0.03, 0.1, 0.2))}


def configs():
    """Best configuration per site of the headline cases (from the stored results)."""
    d, _ = R.load()
    po = pd.read_csv(R.RES / "param_optimum.csv")
    po = po[(po.status == "ok") & (po.cold != "lng")]
    out = {}
    for site in R.ORDER:
        c = {}
        x = R.db_best(d, lng=True).loc[site]
        c["MgMOF74_lng"] = (x.sorbent, x.drying, x.cold, {})
        x = R.db_best(d).loc[site]
        c["best_MOF"] = (x.sorbent, x.drying, x.cold, {})
        x = R.best(R.tgt(d), ["site"]).set_index("site").loc[site]
        c["reference"] = (x.sorbent, x.drying, x.cold, {})
        for q in (55,):
            y = po[(po.sorbent == f"PO:Q{q}_KH0.1") & (po.site == site)]
            if len(y):
                b = y.loc[y.lcoc.idxmin()]
                c[f"KH0.1_Q{q}"] = (b.sorbent, b.drying, b.cold, {})
        out[site] = c
    return out


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma, sorbents, study5
    from ..levers import Case, with_
    study5.register()
    prisma.register()
    for q in (55.0,):
        sorbents.register(sorbents.parametric(f"PO:Q{q:g}_KH0.1", 0.1, q, 4.0, S_N2_298=20000.0, cost=10.0,
                                              water="phob"))
    site, cfg, vsel = args
    w = cs.load(site)
    rows = []
    for vname, kw in VARIANTS.items():
        if vsel and vname not in vsel:
            continue
        for name, (sorb, dry, cold, extra) in cfg.items():
            case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **extra, **kw)
            res = plant.resources(w, case.prm)
            r = plant.evaluate(case, w, res)
            rows.append(dict(site=site, config=name, variant=vname, status=r["status"], lcoc=r.get("lcoc"),
                             p_des=r.get("p_des"), elec_vac_GJ=r.get("elec_vac_GJ"), T_design=r.get("T_design")))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Madrid")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variants", default="", help="comma list; output vacuum_pump_cost_<first>.csv")
    a = ap.parse_args()
    cf = configs()
    sites = R.ORDER if a.sites == "all" else a.sites.split(",")
    with ProcessPoolExecutor(a.workers) as ex:
        vsel = a.variants.split(",") if a.variants else []
        rows = [r for rs in ex.map(_job, [(s, cf[s], vsel) for s in sites]) for r in rs]
    df = pd.DataFrame(rows)
    out = "vacuum_pump_cost" + (f"_{vsel[0]}" if vsel else "") + ("" if a.sites == "all" else "_test")
    df.to_csv(R.RES / f"{out}.csv", index=False)
    print(df.pivot_table(index=["site", "config"], columns="variant", values="lcoc").round(0).to_string())
    print(df.pivot_table(index=["site", "config"], columns="variant", values="p_des").to_string())
