"""Shallow beds of 0.5 mm beads: structure cost, structure heat capacity and bed depth, and number of cycles per year of
the ambient and the headline configurations, every site.
python -m dacsys.sensitivity.shallow_beds [--sites all] [--workers N] -> results_dac/study5/shallow_beds.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .. import results as R
from .adsorbent_limits import G_BASE, _register, contactor, material
from .vacuum_pump_cost import configs

VARIANTS = {"base": {}, "cost2": dict(g=2.0), "cost3": dict(g=3.0), "cp2": dict(cp=2.0),
            "cost2_cp2": dict(g=2.0, cp=2.0), "N10": dict(N=10.0), "N20": dict(N=20.0),
            "N20_cost05": dict(N=20.0, g=0.5)}


def _row(site, config, variant, r, am, am_lt):
    L, op = r["L"], r["op"]
    n, kin = L["cycles"][op], L["kin"]
    used = L["co2"][op] * 3600.0 / (L["wcap"][op] * r["sorbent_kg"])
    med = lambda k: float(np.median(np.asarray(kin[k])[op]))      # noqa: E731
    return dict(site=site, config=config, variant=variant, status=r["status"], lcoc=r["lcoc"], amine=am,
                amine_longterm=am_lt, p_des=r["p_des"], sorbent_kg=r["sorbent_kg"], hours=int(op.sum()),
                cycles_h=float(np.median(n)), cycles_yr=float(n.sum()), cycles_used_yr=float(used.sum()),
                L_bed=med("L"), u=med("u"), k_ldf=med("k_ldf"), N=med("N"), f_load=med("f"))


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma, study5
    from ..levers import Case, Prm, with_
    site, cfg, names = args
    study5.register()
    prisma.register()
    w, p0 = cs.load(site), Prm()
    res = plant.resources(w, p0)
    am = plant.amine(w, res, p0)["amine_lcoc_base"]
    am_lt = plant.amine(w, res, Prm(amine_present=False, amine_sorbent=0.0))["amine_lcoc_base"]
    sb = _register(material(0.1, 55.0, "M1"))
    rows = []
    for name in names:
        if name in cfg:
            sorb, dry, cold, extra = cfg[name]
            case, var = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **extra), "base"
        else:
            con, var = name.split(":")
            v = VARIANTS[var]
            kw = contactor(con, sb, g=G_BASE * v.get("g", 1.0))
            case = with_(Case(site=site), sorbent=sb.name, drying="none", cold="ambient", **kw)
            if "cp" in v:
                case = with_(case, cp_contactor=v["cp"] * plant.c_structure(sb, case.prm))
            if "N" in v:
                case = with_(case, ldf_N=v["N"])
            name = f"KH0.1_Q55_{con}"
        r = plant.evaluate(case, w, res, keep_op=True)
        rows.append(_row(site, name, var, r, am, am_lt) if r["status"] == "ok"
                    else dict(site=site, config=name, variant=var, status=r["status"], amine=am))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Madrid")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cf = configs()
    sites = R.ORDER if a.sites == "all" else a.sites.split(",")
    groups = [[f"C2:{v}" for v in list(VARIANTS)[:4]], [f"C2:{v}" for v in list(VARIANTS)[4:]],
              ["C0:base", "C1:base", "reference"], ["MgMOF74_lng", "best_MOF"]]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(_job, (s, cf[s], g)) for s in sites for g in groups]):
            rows += f.result()
    df = pd.DataFrame(rows).sort_values(["config", "variant", "site"])
    df["ratio"] = df.lcoc / df.amine
    df.to_csv(R.RES / ("shallow_beds.csv" if a.sites == "all" else "shallow_beds_test.csv"), index=False)
    print(df.groupby(["config", "variant"]).agg(
        n=("ratio", "size"), med=("ratio", "median"), lo=("ratio", "min"), hi=("ratio", "max"), wins=("ratio", lambda x: (x < 1).sum()),
        L=("L_bed", "median"), ch=("cycles_h", "median"), cy=("cycles_yr", "median"), cmin=("cycles_yr", "min"),
        cmax=("cycles_yr", "max"), used=("cycles_used_yr", "median")).round(4).to_string())
