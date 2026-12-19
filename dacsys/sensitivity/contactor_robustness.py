"""Isotherm error and contactor parameters, every site.

Part U (isotherm error): the headline database configurations (vacuum_pump_cost.configs) with all CO2 site capacities
    x1.5 and x2 (affinity constants kept); uptake_and_chiller covers x0.5.
Part T (target adsorbent): the hydrophobic K_H 0.1 mol/kg/Pa, Q_st 55 kJ/mol adsorbent of adsorbent_limits (material M1)
    in 2, 1 and 0.5 mm beads (C0, C1, C2; structure 40,400 USD/m3), no dryer, ambient cooling, and the reference
    adsorbent of the main study (its base design):
      base        as in adsorbent_limits
      Uhx20/80    wall heat-transfer coefficient 20 / 80 W/m2K instead of 40 (PrISMa parameter list, Fig. S74)
      d15/d40     tube inside diameter 15 / 40 mm instead of 25 mm (a_hx = 4/d; tube heat capacity follows)
      dP100/1000  contactor pressure drop 100 / 1,000 Pa instead of 300 Pa (the amine plant keeps its own data)
      price20     adsorbent price 20 USD/kg instead of 10; life5: 5 instead of 10 years; price20_life5: both
      vac_scaled  NETL vacuum-pump cost per kW scaled by the Seider ratio between the desorption pressure and the
                  NETL suction pressure (plant.vac_cost_seider, model "seider"), desorption pressure 0.01-0.2 bar
    Each row also carries the amine LCOC with the long-term energy demand and no explicit sorbent (amine_variants).
python -m dacsys.sensitivity.contactor_robustness [--sites all] [--workers N] [--parts U,T]
    -> results_dac/study5/contactor_robustness.csv"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .. import results as R
from .adsorbent_limits import G_BASE, contactor, material, _register
from .uptake_and_chiller import scaled
from .vacuum_pump_cost import configs

OUT = R.RES / "contactor_robustness.csv"
UPTAKE = {"uptake15": 1.5, "uptake20": 2.0}
TVAR = {"base": ({}, {}), "Uhx20": (dict(U_hx=0.02), {}), "Uhx80": (dict(U_hx=0.08), {}),
        "d15": (dict(a_hx=4.0 / 0.015), {}), "d40": (dict(a_hx=4.0 / 0.040), {}),
        "dP100": (dict(dP_contactor=100.0), {}), "dP1000": (dict(dP_contactor=1000.0), {}),
        "price20": ({}, dict(price=20.0)), "life5": ({}, dict(life=5.0)),
        "price20_life5": ({}, dict(price=20.0, life=5.0)),
        "vac_scaled": (dict(vac_cost_model="seider", p_des_opt=(0.01, 0.03, 0.1, 0.2)), {})}
TCONS = ("C0", "C1", "C2")


def _amines(w, res, site):
    from .. import plant
    from ..levers import Case, Prm, with_
    am = plant.amine(w, res, Prm())["amine_lcoc_base"]
    am_lt = plant.amine(w, res, with_(Case(site=site), amine_present=False, amine_sorbent=0.0).prm)["amine_lcoc_base"]
    return am, am_lt


def _row(site, part, config, variant, case, r, am, am_lt):
    row = dict(site=site, part=part, config=config, variant=variant, sorbent=case.sorbent, drying=case.drying,
               cold=case.cold, status=r.get("status"), lcoc=r.get("lcoc", np.nan), amine=am, amine_longterm=am_lt,
               heat_GJ=r.get("heat_GJ", np.nan), elec_GJ=r.get("elec_GJ", np.nan),
               sorbent_kg=r.get("sorbent_kg", np.nan), p_des=r.get("p_des", np.nan), cycles=np.nan, k_ldf=np.nan,
               f_load=np.nan, u=np.nan, L_bed=np.nan)
    if r.get("status") == "ok" and "L" in r:
        L, op = r["L"], r["op"]
        row["cycles"] = float(np.median(L["cycles"][op]))
        kin = L.get("kin")
        if kin is not None and case.prm.kinetics == "ldf":
            for k_out, k_in in (("k_ldf", "k_ldf"), ("f_load", "f"), ("u", "u"), ("L_bed", "L")):
                v = np.asarray(kin.get(k_in, np.nan), dtype=float)
                row[k_out] = float(np.median(v[op])) if v.ndim else float(v)
    return row


def _job(args):
    site, cfg, parts, tsel = args
    from .. import climate_sites as cs
    from .. import plant, prisma, sorbents, study5
    from ..levers import Case, Prm, with_
    study5.register()
    prisma.register()
    sorbents.register(sorbents.parametric("PO:Q55_KH0.1", 0.1, 55.0, 4.0, S_N2_298=20000.0, cost=10.0, water="phob"))
    w = cs.load(site)
    res = plant.resources(w, Prm())
    am, am_lt = _amines(w, res, site)
    rows = []
    if "U" in parts:
        for vname, v in UPTAKE.items():
            for name in ("MgMOF74_lng", "best_MOF", "reference"):
                sorb, dry, cold, extra = cfg[name]
                case = with_(Case(site=site), sorbent=scaled(sorb, v), drying=dry, cold=cold, **extra)
                r = plant.evaluate(case, w, res, keep_op=True)
                rows.append(_row(site, "U", name, vname, case, r, am, am_lt))
    if "T" in parts:
        for vname, (pkw, mkw) in TVAR.items():
            if tsel and vname not in tsel:
                continue
            m = dict(material(0.1, 55.0, "M1"), **mkw)
            sb = _register(m)
            for c in TCONS:
                kw = contactor(c, sb, g=G_BASE)
                kw.update(De_factor=m["De"], life_sorbent=m["life"], **pkw)
                case = with_(Case(site=site), sorbent=sb.name, drying="none", cold="ambient", **kw)
                rp = plant.resources(w, case.prm) if pkw else res
                r = plant.evaluate(case, w, rp, keep_op=True)
                rows.append(_row(site, "T", f"KH0.1_Q55_{c}", vname, case, r, am, am_lt))
            if mkw:
                continue
            sorb, dry, cold, extra = cfg["reference"]
            case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **extra, **pkw)
            rp = plant.resources(w, case.prm) if pkw else res
            r = plant.evaluate(case, w, rp, keep_op=True)
            rows.append(_row(site, "T", "reference", vname, case, r, am, am_lt))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Madrid")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--parts", default="U,T")
    a = ap.parse_args()
    cf = configs()
    sites = list(R.ORDER) if a.sites == "all" else a.sites.split(",")
    parts = a.parts.split(",")
    out = OUT if a.sites == "all" else OUT.with_name("contactor_robustness_test.csv")
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [(s, cf[s], ["U"], []) for s in sites if "U" in parts]
        jobs += [(s, cf[s], ["T"], [v]) for s in sites for v in TVAR if "T" in parts]
        futs = [ex.submit(_job, j) for j in jobs]
        for k, fu in enumerate(as_completed(futs)):
            rows += fu.result()
            pd.DataFrame(rows).to_csv(out, index=False)
            print(k + 1, "/", len(futs), flush=True)
    df = pd.DataFrame(rows)
    df["ratio"] = df.lcoc / df.amine
    df["ratio_longterm"] = df.lcoc / df.amine_longterm
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(df.groupby(["part", "config", "variant"]).ratio.agg(["median", "min", "max", lambda x: (x < 1).sum()]).round(2))
