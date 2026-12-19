"""Limits of the adsorbent and of the contactor for ambient physisorption DAC.

Hydrophobic one-site Langmuir adsorbents (PrISMa water class "phob", CO2/N2 selectivity 20 000), as the model adsorbents
of the main study, on

  isotherm grid   K_H(298 K) 0.03, 0.1, 0.3, 1.0 mol/kg/Pa x Q_st 45, 50, 55, 60 kJ/mol (physisorption range: the
                  largest Q_st of the 1,115 prescreened PrISMa MOFs is 59.9 kJ/mol) and 70, 90 kJ/mol (extrapolation)
  property ladder (cumulative, on the best isotherms)
                  M2 q_s 8 mmol/g (open-metal-site density of Mg2(dobdc) 8.24 mmol/g, Mason et al. 2011)
                  M3 + c_p 0.6 kJ/kg K (PrISMa 5th percentile), crystal density 0.8 g/cm3, macropore diffusivity x2
                  M4 + price 8 USD/kg (DeSantis et al. 2017, Mg2(dobdc) by LAG, "potential"), life 25 yr
                  M4x M4 at 0.85 USD/kg (zeolite 13X, Kim et al. ESI Table S8)
  contactors      C0 2 mm beads in 25 mm tubes (base), C1 1 mm and C2 0.5 mm beads (commercial LiLSX / LiX beads of
                  0.4-0.8 mm), C3a/C3b adsorbent-coated finned heat exchanger with 0.12 / 0.3 mm layers (Gluesenkamp
                  et al. 2020, Table 5: 0.51 kg Al per 0.084 kg sorbent, metal thermal mass 0.46 kJ/K, and 2.1 kg Cu +
                  0.5 kg Al per 0.766 kg sorbent, 1.25 kJ/K; the heat-transfer fluid is not counted, as for the tube
                  contactor; coating-to-metal h 150 W/m2K, within 110-180 W/m2K of consolidated beds, Gordeeva and
                  Aristov 2022, Table 1), C4 hollow fibres cooled in the bore (Lively et al., US 8,133,308, Example 2:
                  OD 1200, ID 320 um, wall 0.44 mm, 75 wt% sorbent, 0.33 kg polymer
                  per kg sorbent, bore area 1.14 m2 per kg sorbent; indication only), C5 limit without mass-transfer
                  resistance and structure heat capacity.

The contactor structure is costed per contactor volume (Sabatino et al. 2021, 2,000-50,000 USD/m3): the base
25 USD/kg x 3 of the packed tubes is 40,400 USD/m3 at 538 kg adsorbent per m3; 2,000 and 10,000 USD/m3 are tested.
Cycles are capped at 4 per hour (valve timing, main study); 12 per hour is tested for the structured contactors.
Energy: off-grid solar (base), grid power and gas at the prices of Kim et al. (ESI Table S10) and free waste heat with
grid power; amine DAC on the same energy.

python -m dacsys.sensitivity.adsorbent_limits [--sites all|Madrid,...] [--workers N] [--parts A,B,...]
    -> results_dac/study5/adsorbent_limits.csv (appends; finished variant x site rows are skipped)
"""
from __future__ import annotations

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .. import results as R

OUT = R.RES / "adsorbent_limits.csv"
KH = (0.03, 0.1, 0.3, 1.0)
Q_PHYS = (45.0, 50.0, 55.0, 60.0)
Q_EXTRA = (70.0, 90.0)
LADDER_ISO = ((0.1, 55.0), (0.1, 60.0), (0.3, 55.0), (0.3, 60.0), (0.3, 90.0))
ARCH = (("none", "ambient"), ("freeze", "vcr"))

BASE_MAT = dict(qs=4.0, cp=0.85, rho=1.17, De=1.0, price=10.0, life=10.0)
LADDER = {"M1": {}, "M2": dict(qs=8.0), "M3": dict(qs=8.0, cp=0.6, rho=0.8, De=2.0),
          "M4": dict(qs=8.0, cp=0.6, rho=0.8, De=2.0, price=8.0, life=25.0),
          "M4x": dict(qs=8.0, cp=0.6, rho=0.8, De=2.0, price=0.85, life=25.0)}

# contactor-structure cost per contactor volume, bare erected (USD/m3); base = 25 USD/kg x 3 at 538 kg/m3
G_BASE = 25.0 * 3.0 * 1170.0 * (1 - 0.27) * (1 - 0.37)
CP_AL, CP_POLY = 0.90, 1.6            # kJ/kg K: aluminium (Incropera Table A.1); polymer (US 8,133,308, Example 2)
AIR_GAP = 2.2e-3                      # m, air channel of the structured contactors (100 cpsi monolith channel)


def material(kh, q, lvl):
    m = dict(BASE_MAT, kh=kh, q=q, **LADDER[lvl])
    return m


def mat_name(m):
    return (f"L:KH{m['kh']:g}_Q{m['q']:g}_qs{m['qs']:g}_cp{m['cp']:g}_rho{m['rho']:g}_De{m['De']:g}"
            f"_p{m['price']:g}_life{m['life']:g}")


def contactor(code, sb, g=None, cyc=4.0, h=None):
    """Plant parameters (Prm fields) of a contactor for sorbent sb. g: structure cost per contactor volume (USD/m3)."""
    from .. import kinetics, plant
    from ..levers import Prm
    p0 = Prm()
    kw = dict(kinetics="ldf", max_cycles_per_h=cyc)
    if code == "C0":
        kw.update(contactor="beads", d_pellet=2.0e-3)
    elif code == "C1":
        kw.update(contactor="beads", d_pellet=1.0e-3)
    elif code == "C2":
        kw.update(contactor="beads", d_pellet=0.5e-3)
    elif code in ("C3a", "C3b"):
        # metal heat capacity per kg adsorbent from Gluesenkamp et al. 2020, Table 5 (HX-only, without fluid)
        delta, cpm = (0.12e-3, 0.46 / 0.084) if code == "C3a" else (0.3e-3, 1.25 / 0.766)
        # one-sided layer of thickness delta = slab of half-thickness delta (wall 2 delta) between air channels
        rho_layer = sb.rho * 1e3 * (1 - p0.eps_macro)
        area_kg = 1.0 / (delta * rho_layer)                     # m2 metal-coating interface per kg adsorbent
        kw.update(contactor="monolith", mono_wall=2 * delta, mono_pitch=2 * delta + AIR_GAP, cp_contactor=cpm,
                  U_hx=(h or 150.0) / 1e3)
        kw["a_hx"] = area_kg * plant.contactor_rho_s(sb, p0)    # plant: U a / rho_s = h x area per kg
    elif code == "C4":
        wall = 0.44e-3                                          # fibre wall, CO2 enters from the shell side
        u = 1.0 / (1.0 / 5.0 + wall / 0.25 * 1e3)               # kW/m2K: bore h 5000 W/m2K, wall k 0.25 W/m K
        kw.update(contactor="monolith", mono_wall=2 * wall, mono_pitch=2 * wall / (1 - np.sqrt(0.5)),
                  cp_contactor=0.33 * CP_POLY, U_hx=u)
        kw["a_hx"] = 1.14 * plant.contactor_rho_s(sb, p0)
    elif code == "C5":
        kw.update(kinetics="none", cp_contactor=0.0, a_hx=p0.a_hx * 1e3)
    else:
        raise KeyError(code)
    if g is not None:
        from dataclasses import replace
        pg = replace(p0, **{k: v for k, v in kw.items() if k != "kinetics"})
        rho_s = kinetics.geometry(pg, sb)["rho_s"] if code != "C5" else kinetics.geometry(p0, sb)["rho_s"]
        kw["c_contactor"] = g / (p0.contactor_fab * rho_s)
    return kw


ENERGY = {"offgrid": {}, "grid": dict(energy_mode="grid"), "waste": dict(energy_mode="grid", c_heat_grid=0.0)}


def variants():
    """(part, material dict, contactor code, g, cycle cap, h, energy)."""
    out = []
    cons = ("C0", "C1", "C2", "C3a", "C3b", "C4", "C5")
    for kh, q in itertools.product(KH, Q_PHYS + Q_EXTRA):                       # A: isotherm x contactor
        for c in cons:
            out.append(("A", material(kh, q, "M1"), c, G_BASE, 4.0, None, "offgrid"))
    for (kh, q), lvl in itertools.product(LADDER_ISO, ("M2", "M3", "M4", "M4x")):  # B: property ladder
        for c in cons:
            out.append(("B", material(kh, q, lvl), c, G_BASE, 4.0, None, "offgrid"))
    for (kh, q), lvl in itertools.product(LADDER_ISO + ((0.03, 50.0),), ("M1", "M4")):
        for c in cons:
            for g in (2000.0, 10000.0):                                          # C: structure cost
                out.append(("C", material(kh, q, lvl), c, g, 4.0, None, "offgrid"))
        for c in ("C3a", "C3b", "C4", "C5"):                                     # D: 12 cycles per hour
            out.append(("D", material(kh, q, lvl), c, G_BASE, 12.0, None, "offgrid"))
        for c in ("C3a", "C3b"):                                                 # E: coating h 110 / 180 W/m2K
            for h in (110.0, 180.0):
                out.append(("E", material(kh, q, lvl), c, G_BASE, 4.0, h, "offgrid"))
    for (kh, q), lvl in itertools.product(((0.03, 50.0), (0.1, 50.0)), ("M2", "M3", "M4", "M4x")):   # G: ladder at Q_st 50
        for c in cons:
            out.append(("G", material(kh, q, lvl), c, G_BASE, 4.0, None, "offgrid"))
    for (kh, q, lvl), c, en in itertools.product(((0.03, 50.0, "M1"), (0.1, 55.0, "M1"), (0.3, 60.0, "M4")),
                                                 ("C0", "C2", "C3a", "C5"), ("grid", "waste")):   # F: energy
        out.append(("F", material(kh, q, lvl), c, G_BASE, 4.0, None, en))
    return out


def key(v):
    part, m, c, g, cyc, h, en = v
    return f"{part}|{mat_name(m)}|{c}|{g:.0f}|{cyc:g}|{h or 0:g}|{en}"


def _register(m):
    from dataclasses import replace
    from .. import sorbents
    name = mat_name(m)
    s = sorbents.parametric(name, m["kh"], m["q"], m["qs"], S_N2_298=20000.0, cost=m["price"], water="phob")
    sorbents.register(replace(s, cp=m["cp"], rho=m["rho"]))
    return sorbents.get(name)


_W = {}


def _weather(site):
    from .. import climate_sites as cs
    from .. import plant
    from ..levers import Prm
    if site not in _W:
        w = cs.load(site)
        _W[site] = (w, plant.resources(w, Prm()))
    return _W[site]


def _job(args):
    v, sites, archs = args
    from .. import plant, study5
    from ..levers import Case, Prm, with_
    study5.register()
    part, m, c, g, cyc, h, en = v
    sb = _register(m)
    kw = contactor(c, sb, g=g, cyc=cyc, h=h)
    kw.update(ENERGY[en], De_factor=m["De"], life_sorbent=m["life"])
    rows = []
    for site in sites:
        w, res = _weather(site)
        amine = plant.amine(w, res, with_(Case(site=site), **ENERGY[en]).prm)["amine_lcoc_base"]
        for d, cold in archs:
            case = with_(Case(site=site), sorbent=sb.name, drying=d, cold=cold, **kw)
            r = plant.evaluate(case, w, res, keep_op=True)
            row = dict(key=key(v), part=part, **{f"m_{k}": x for k, x in m.items()}, contactor=c, g=g, cyc_cap=cyc,
                       h=h or np.nan, energy=en, site=site, drying=d, cold=cold, status=r.get("status"),
                       lcoc=r.get("lcoc", np.nan), amine=amine, sorbent_kg=r.get("sorbent_kg", np.nan),
                       heat_GJ=r.get("heat_GJ", np.nan), elec_GJ=r.get("elec_GJ", np.nan),
                       wcap=r.get("wcap_mmolg", np.nan), purity=r.get("purity", np.nan),
                       c_contactor=kw.get("c_contactor", np.nan), cycles=np.nan, k_ldf=np.nan, f_load=np.nan)
            if r.get("status") == "ok":
                L, op = r["L"], r["op"]
                row["cycles"] = float(np.median(L["cycles"][op]))
                if case.prm.kinetics == "ldf":
                    kin = L["kin"]
                    row.update(k_ldf=float(np.median(np.asarray(kin["k_ldf"])[op])),
                               f_load=float(np.median(np.asarray(kin["f"])[op])))
            rows.append(row)
    return rows


def run(workers, sites, parts=None, test=False, archs=ARCH, cons=None, out=None):
    jobs = [v for v in variants() if (not parts or v[0] in parts) and (not cons or v[2] in cons)]
    out = OUT.with_name("adsorbent_limits_test.csv") if test else (OUT.with_name(out) if out else OUT)
    done = set()
    if out.exists():
        old = pd.read_csv(out, usecols=["key", "site"])
        done = set(zip(old.key, old.site))
    pend = []
    for v in jobs:
        s = [x for x in sites if (key(v), x) not in done]
        if s:
            pend.append((v, s, archs))
    print(len(pend), "of", len(jobs), "variants to run on", len(sites), "sites", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_job, a) for a in pend]
        for k, f in enumerate(as_completed(futs)):
            pd.DataFrame(f.result()).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(k + 1, "/", len(pend), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Madrid")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--parts", default="")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--count", action="store_true")
    # "none": only the no-dryer ambient architecture (freeze-out with a heat pump was never chosen for these
    # hydrophobic adsorbents in parts A and B)
    ap.add_argument("--arch", default="both")
    ap.add_argument("--contactors", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.count:
        v = variants()
        print(len(v), pd.Series([x[0] for x in v]).value_counts().to_dict())
    else:
        sites = list(R.ORDER) if a.sites == "all" else a.sites.split(",")
        run(a.workers, sites, a.parts.split(",") if a.parts else None, a.test, ARCH if a.arch == "both" else ARCH[:1],
            a.contactors.split(",") if a.contactors else None, a.out or None)
