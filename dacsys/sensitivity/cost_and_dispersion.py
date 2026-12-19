"""Process contingency, axial dispersion and adsorbent life, every site.

Variants: tpc147 (bare erected to total plant cost 1.47 instead of 1.38: the NETL DAC system account with process
contingency), disp (axial dispersion added to the LDF resistance, Ruthven 1984), life5 (adsorbent replaced every 5 yr).
Part H: headline configurations (MgMOF74_lng, best_MOF, reference) with tpc147 and, for the two MOFs, life5.
Part T: the target adsorbent of adsorbent_limits in 2, 1 and 0.5 mm beads (C0, C1, C2) and the reference adsorbent with
    tpc147 and disp.
python -m dacsys.sensitivity.cost_and_dispersion [--sites all] [--workers N] [--parts H,T]
    -> results_dac/study5/cost_and_dispersion.csv"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .. import results as R
from .adsorbent_limits import G_BASE, contactor, material, _register
from .vacuum_pump_cost import configs

OUT = R.RES / "cost_and_dispersion.csv"
HVAR = {"tpc147": dict(f_tpc=1.47), "life5": dict(life_sorbent=5.0)}
TVAR = {"tpc147": (dict(f_tpc=1.47), {}), "disp": (dict(axial_disp=True), {})}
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
    if "H" in parts:
        for vname, kw in HVAR.items():
            for name in ("MgMOF74_lng", "best_MOF", "reference"):
                if vname == "life5" and name == "reference":
                    continue
                sorb, dry, cold, extra = cfg[name]
                case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **dict(extra, **kw))
                r = plant.evaluate(case, w, res, keep_op=True)
                rows.append(_row(site, "H", name, vname, case, r, am, am_lt))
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
    ap.add_argument("--parts", default="H,T")
    a = ap.parse_args()
    cf = configs()
    sites = list(R.ORDER) if a.sites == "all" else a.sites.split(",")
    parts = a.parts.split(",")
    out = OUT if a.sites == "all" else OUT.with_name("cost_and_dispersion_test.csv")
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [(s, cf[s], ["H"], []) for s in sites if "H" in parts]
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
