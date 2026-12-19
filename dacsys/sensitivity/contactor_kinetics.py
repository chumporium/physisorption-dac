"""Mass-transfer-limited adsorption step (kinetics.py) for the headline configurations.

Variants: equilibrium step, LDF in the packed multi-tubular column with 2 mm beads (base), beads of
0.5, 1 and 4 mm, the 100 cpsi monolith of Stampi-Bombelli and Mazzotti 2024 with 0.3 and 1.8 mm walls, pore
diffusivity x0.5 and x2, a contactor pressure drop of 1000 Pa, thinner contactor tubes and a lighter contactor
structure (0.3 kJ/kg K); the ldfN variants let the plant choose the transfer units from a wider set. Reports the LCOC
ratio to the
amine benchmark and, over the operating hours, the median cycles per hour, loading factor, adsorption step, partition
coefficient and bed temperature rise.
python -m dacsys.sensitivity.contactor_kinetics [--sites all] [--workers N] ->
results_dac/study5/contactor_kinetics.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .. import results as R
from .vacuum_pump_cost import configs

B = dict(kinetics="ldf", contactor="beads")
M = dict(kinetics="ldf", contactor="monolith")
VARIANTS = {"none": dict(kinetics="none"), "ldf": dict(kinetics="ldf"),
            "ldf_d05": dict(B, d_pellet=0.5e-3), "ldf_d1": dict(B, d_pellet=1.0e-3), "ldf_d4": dict(B, d_pellet=4.0e-3),
            "ldf_mono03": dict(M, mono_wall=0.3e-3), "ldf_mono18": dict(M, mono_wall=1.8e-3),
            "ldf_De05": dict(kinetics="ldf", De_factor=0.5), "ldf_De2": dict(kinetics="ldf", De_factor=2.0),
            # LDF coefficient fitted to measured breakthrough of 2 mm Na-X beads at 383-420 ppm
            # (breakthrough_validation): 4-8 times the model value
            "ldf_De4": dict(kinetics="ldf", De_factor=4.0), "ldf_De8": dict(kinetics="ldf", De_factor=8.0),
            "ldf_dp1000": dict(kinetics="ldf", dP_contactor=1000.0),
            # heat capacity of the contactor structure: thinner tubes (BWG 18) and 0.3 kJ/kg K
            "tube12": dict(kinetics="ldf", tube_wall=1.24e-3), "cp03": dict(kinetics="ldf", cp_contactor=0.3)}
# transfer units chosen by cost (least-inventory step or N = 5, 10, 20) instead of the base options (None, 5)
N_OPT = (None, 5.0, 10.0, 20.0)
VARIANTS.update({"ldfN": dict(kinetics="ldf", ldf_N_opt=N_OPT),
                 "ldfN_d05": dict(B, ldf_N_opt=N_OPT, d_pellet=0.5e-3),
                 "ldfN_mono03": dict(M, ldf_N_opt=N_OPT, mono_wall=0.3e-3)})


def _job(args):
    from .. import climate_sites as cs
    from .. import kinetics, plant, prisma, sorbents, study5
    from ..levers import Case, Prm, with_
    study5.register()
    prisma.register()
    sorbents.register(sorbents.parametric("PO:Q55_KH0.1", 0.1, 55.0, 4.0, S_N2_298=20000.0, cost=10.0, water="phob"))
    site, cfg, vsel = args
    w = cs.load(site)
    res = plant.resources(w, Prm())
    amine = plant.amine(w, res, Prm())["amine_lcoc_base"]
    rows = []
    for vname, kw in VARIANTS.items():
        if vsel and vname not in vsel:
            continue
        for name, (sorb, dry, cold, extra) in cfg.items():
            case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **extra, **kw)
            r = plant.evaluate(case, w, res, keep_op=True)
            row = dict(site=site, config=name, variant=vname, status=r["status"], lcoc=r.get("lcoc"), amine=amine,
                       T_design=r.get("T_design"), p_des=r.get("p_des"), sorbent_kg=r.get("sorbent_kg"),
                       elec_fan_GJ=r.get("elec_fan_GJ"), ldf_N_opt=r.get("ldf_N"), heat_des_GJ=r.get("heat_des_GJ"))
            if r["status"] == "ok":
                L, op, sb = r["L"], r["op"], r["sb"]
                row.update(cycles=float(np.median(L["cycles"][op])), wcap_mmolg=r["wcap_mmolg"])
                if case.prm.kinetics == "ldf":
                    kin = L["kin"]
                    med = lambda a: float(np.median(np.asarray(a)[op]))      # noqa: E731
                    row.update(K=med(kin["K"]), k_ldf=med(kin["k_ldf"]), N=med(kin["N"]), theta=med(kin["theta"]),
                               f_load=med(kin["f"]), t_ads_min=med(kin["t_ads"]) / 60.0, u=med(kin["u"]),
                               L_bed=med(kin["L"]), k_gas=med(kin["k_gas"]), purity=r.get("purity"),
                               dT_rise=kinetics.dT_rise(case.prm, sb))
            rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Madrid")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variants", default="")
    a = ap.parse_args()
    cf = configs()
    sites = R.ORDER if a.sites == "all" else a.sites.split(",")
    vsel = a.variants.split(",") if a.variants else []
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(_job, [(s, cf[s], vsel) for s in sites]) for r in rs]
    df = pd.DataFrame(rows)
    df["ratio"] = df.lcoc / df.amine
    name = "contactor_kinetics" + (f"_{vsel[0]}" if vsel else "") + ("" if a.sites == "all" else "_test")
    df.to_csv(R.RES / f"{name}.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.pivot_table(index=["site", "config"], columns="variant", values="ratio").round(2).to_string())
    print(df.pivot_table(index=["site", "config"], columns="variant", values="cycles").round(2).to_string())
    print(df[df.variant.str.startswith("ldf")][["site", "config", "variant", "K", "k_ldf", "N", "theta", "f_load", "t_ads_min",
                                              "u", "L_bed", "dT_rise", "sorbent_kg"]].round(4).to_string())
