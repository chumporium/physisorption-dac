"""Mg-MOF-74 with its experimental CO2 isotherm (base, prisma.EXPERIMENTAL) against the PrISMa (GCMC) fit.

Experimental isotherm: dual-site Langmuir of Mason et al. (Energy Environ. Sci. 2011, 4, 3030; ESI Table S6), fitted
to volumetric data at 278-473 K (Dietzel et al., Herm et al., Mason et al.):
  q_sat,A = 6.8 mol/kg, b_A0 = 2.44e-11 1/Pa, E_A = 42 kJ/mol; q_sat,B = 9.9 mol/kg, b_B0 = 1.39e-10 1/Pa, E_B = 24 kJ/mol
heat of adsorption 42 kJ/mol (isosteric heat for 0-8 mol/kg, Dietzel et al., as used by Mason et al.). Cross-check:
Queen et al. (Chem. Sci. 2014, 5, 4569; ESI Table S3) dual-site Langmuir-Freundlich at 25, 35 and 45 C. Other properties
(heat capacity, density, N2 and water isotherms, price) are those of the PrISMa entry.
python -m dacsys.sensitivity.mgmof74_isotherm            -> comparison of the isotherms (printed,
mgmof74_isotherm_iso.csv)
python -m dacsys.sensitivity.mgmof74_isotherm --run [--workers N] -> headline Mg-MOF-74 LNG configuration at every site
with
       both isotherms -> results_dac/study5/mgmof74_isotherm.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from .. import results as R
from .vacuum_pump_cost import configs

NAME = "PR:MgMOF74"                     # base: Mason et al. isotherm (prisma.register)
FIT = "FIT:MgMOF74"                     # PrISMa fit (sensitivity)
R_KJ = 8.314e-3
MASON = ((6.8, float(np.log(2.44e-11 * 1e5)), 42.0), (9.9, float(np.log(1.39e-10 * 1e5)), 24.0))   # (qs, ln b0 [1/bar], E)
HOA = 42.0
QUEEN = dict(T=(298.15, 308.15, 318.15), qs1=(7.2, 7.1, 7.2), b1=(56.5, 33.4, 18.2), v1=(1.0, 1.0, 1.0),
             qs2=(7.0, 7.7, 7.1), b2=(0.36, 0.22, 0.15), v2=(1.2, 1.1, 1.2))


def register():
    """FIT:MgMOF74 = the PrISMa entry with its own fit; PR:MgMOF74 = the base with the Mason et al. isotherm."""
    from .. import prisma, sorbents
    prisma.register(["MgMOF74"], experimental=False)
    s = sorbents.get(NAME)
    sorbents.register(replace(s, name=FIT))
    prisma.register(["MgMOF74"])
    ex = sorbents.get(NAME)
    assert ex.sites == MASON and ex.hoa == HOA
    return ex


def queen(T, p):
    """Queen et al. 2014 at the measured temperatures; van 't Hoff interpolation of b1, b2 (q_sat, v at 25 C)."""
    T3 = np.array(QUEEN["T"])
    m1, c1 = np.polyfit(1 / T3, np.log(QUEEN["b1"]), 1)
    m2, c2 = np.polyfit(1 / T3, np.log(QUEEN["b2"]), 1)
    b1, b2 = np.exp(c1 + m1 / T), np.exp(c2 + m2 / T)
    v2 = QUEEN["v2"][0]
    return QUEEN["qs1"][0] * b1 * p / (1 + b1 * p) + QUEEN["qs2"][0] * b2 * p ** v2 / (1 + b2 * p ** v2)


def compare():
    from .. import sorbents
    register()
    pr, ex = sorbents.get(FIT), sorbents.get(NAME)
    rows = []
    for T in (195.0, 205.0, 215.0, 225.0, 241.0, 255.0, 273.15, 298.15):
        rows.append(dict(T=T, q_prisma=float(pr.q(T, 4e-4)), q_mason=float(ex.q(T, 4e-4)), q_queen=float(queen(T, 4e-4)),
                         wc_prisma=float(pr.q(T, 4e-4) - pr.q(373.15, 0.1)),
                         wc_mason=float(ex.q(T, 4e-4) - ex.q(373.15, 0.1)),
                         wc_mason_150C=float(ex.q(T, 4e-4) - ex.q(423.15, 0.1))))
    d = pd.DataFrame(rows)
    d["ratio_prisma_mason"] = d.q_prisma / d.q_mason
    return d


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma, study5
    from ..levers import Case, Prm, with_
    study5.register()
    prisma.register()
    register()
    site, cfg = args
    w = cs.load(site)
    res = plant.resources(w, Prm())
    amine = plant.amine(w, res, Prm())["amine_lcoc_base"]
    sorb, dry, cold, extra = cfg["MgMOF74_lng"]
    rows = []
    for label, name in (("prisma", FIT), ("mason", NAME)):
        for vname, kw in (("t100", {}), ("t150", dict(T_des_opt=(373.15, 423.15)))):
            r = plant.evaluate(with_(Case(site=site), sorbent=name, drying=dry, cold=cold, **extra, **kw), w, res)
            rows.append(dict(site=site, isotherm=label, variant=vname, sorbent=name, drying=dry, cold=cold,
                             status=r["status"], lcoc=r.get("lcoc"), amine=amine, T_design=r.get("T_design"),
                             p_des=r.get("p_des"), T_des=r.get("T_des"), wcap_mmolg=r.get("wcap_mmolg"),
                             capex_sorbent=r.get("capex_sorbent"), heat_des_GJ=r.get("heat_des_GJ")))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sites", default="all")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    c = compare()
    c.to_csv(R.RES / "mgmof74_isotherm_iso.csv", index=False)
    print(c.round(3).to_string(index=False))
    if a.run:
        cf = configs()
        sites = R.ORDER if a.sites == "all" else a.sites.split(",")
        with ProcessPoolExecutor(a.workers) as ex:
            rows = [r for rs in ex.map(_job, [(s, cf[s]) for s in sites]) for r in rs]
        df = pd.DataFrame(rows)
        df["ratio"] = df.lcoc / df.amine
        df.to_csv(R.RES / ("mgmof74_isotherm.csv" if a.sites == "all" else "mgmof74_isotherm_test.csv"), index=False)
        print(df.pivot_table(index="site", columns=["isotherm", "variant"], values="ratio").round(2).to_string())
        print(df.groupby(["isotherm", "variant"]).ratio.agg(["median", "min", "max", lambda x: int((x < 1).sum())])
              .round(2).to_string())
