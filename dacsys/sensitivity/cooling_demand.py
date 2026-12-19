"""What sets the cold demand per tonne of CO2.

For the adsorbents of the headline cases (13X, Mg-MOF-74, the best real MOF, the reference target and the K_H 0.1 /
Q_st 55 target), with refrigeration (heat pump) or LNG, three dryers, four design adsorption temperatures and four
recuperator approaches (3, 8, 20 K, none), the cold load of the air train over the year is split into
  air    : sensible cooling of the air (warm coil and chilled coil)
  water  : condensation, frost, freeze-out losses and silica-gel adsorption heat
  ads    : heat of CO2 adsorption
  bed    : cooling of the adsorbent and contactor from the regeneration back to the feed temperature
and expressed per tonne of CO2 over the feasible hours (no energy dispatch), for capture fractions 0.7 / 0.85 / 0.9. The
first two follow the air flow per
tonne of CO2, which depends on the adsorbent only through the cycle recovery; the last two depend on the adsorbent.
python -m dacsys.sensitivity.cooling_demand [--workers N] [--sites a,b] -> results_dac/study5/cooling_demand.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .. import results as R
from .vacuum_pump_cost import configs

SITES = ("Singapore", "Madrid", "London", "Kiruna")
ARCH = (("cond_silica", "vcr"), ("freeze", "vcr"), ("none", "vcr"), ("cond", "lng"), ("freeze", "lng"),
        ("none", "lng"))
T_DES = {"vcr": (225.0, 241.0, 260.0, 280.0), "lng": (195.0, 215.0, 235.0, 255.0)}
DT_REC = (3.0, 8.0, 20.0, None)
ETA = (0.7, 0.85, 0.9)                  # capture fraction (base 0.85)


def sorbent_set(site, cf):
    c = cf[site]
    return {"13X": "13X", "MgMOF74": "PR:MgMOF74", "best_MOF": c["best_MOF"][0], "reference": c["reference"][0],
            "KH0.1_Q55": "PO:Q55_KH0.1"}


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma, sorbents, study5
    from ..levers import Case, with_
    study5.register()
    prisma.register()
    sorbents.register(sorbents.parametric("PO:Q55_KH0.1", 0.1, 55.0, 4.0, S_N2_298=20000.0, cost=10.0, water="phob"))
    site, label, sorb = args
    w = cs.load(site)
    T0C = w["T0"] - 273.15
    rows = []
    for (d, c), eta in ((a, e) for a in ARCH for e in ETA):
        case = with_(Case(site=site), sorbent=sorb, drying=d, cold=c, eta_cap=eta)
        p, sb = case.prm, plant.sorbent_for(case)
        hoa = sb.hoa * 1e3 / plant.M_CO2
        c_bed = sb.cp + plant.c_structure(sb, p)
        for T_design in T_DES[c]:
            for dT_rec in DT_REC:
                if d == "freeze" and dT_rec == DT_REC[0]:
                    dT_rec = p.dT_freeze
                if not plant.valid_design(case, T_design, dT_rec):
                    continue
                L = plant.air_train(w, case, T_design, dT_rec)
                f = L["feasible"]
                if f.sum() == 0:
                    rows.append(dict(site=site, sorbent=label, name=sorb, drying=d, cold=c, eta_cap=eta,
                                     T_design=T_design, dT_rec=dT_rec, hours=0))
                    continue
                ch = L["chilled"]
                co2 = L["co2"]
                ads = np.where(ch, co2 * hoa, 0.0)
                bed = L["Q2_bed"]
                sens = L["sens"]
                tot = L["Q1"] + L["Q2"]
                water = tot - sens - ads - bed
                s_co2 = co2[f].sum() * 1e3                               # MJ/t -> GJ/t below
                g = lambda x: float(x[f].sum() / s_co2)                  # noqa: E731
                rows.append(dict(site=site, sorbent=label, name=sorb, drying=d, cold=c, eta_cap=eta,
                                 T_design=T_design, dT_rec=dT_rec, hours=int(f.sum()), cold_GJ=g(tot), air_GJ=g(sens), water_GJ=g(water),
                                 ads_GJ=g(ads), bed_GJ=g(bed), air_kg_per_kg=float(f.sum() / co2[f].sum()),
                                 wcap_mmolg=float(np.mean(L["wcap"][f]) / plant.M_CO2 * 1e3),
                                 T_ads_mean=float(L["T_ads"][f].mean())))
    return rows


def summary(df):
    df = df[df.hours > 0].copy()
    df["sorb_share"] = (df.ads_GJ + df.bed_GJ) / df.cold_GJ
    pd.set_option("display.width", 250)
    key = ["site", "drying", "cold", "eta_cap", "T_design", "dT_rec"]
    df["dT_rec"] = df.dT_rec.fillna(-1)
    s = df.groupby(key).cold_GJ.agg(lambda x: x.max() / x.min() - 1).rename("spread")
    print("spread of cold demand over the adsorbents (max/min - 1), by recuperator approach and dryer:")
    print(s.groupby(["dT_rec", "cold"]).describe()[["50%", "max"]].round(3).to_string())
    print("median cold demand (GJ/t) by capture fraction, dryer and cold source (all sorbents, T_design, approaches):")
    print(df.groupby(["cold", "drying", "eta_cap"]).cold_GJ.median().unstack().round(2).to_string())
    print("spread over the adsorbents by capture fraction:")
    print(s.groupby(["eta_cap", "cold"]).describe()[["50%", "max"]].round(3).to_string())
    df = df[df.eta_cap == 0.85]
    print("adsorbent-dependent share (heat of adsorption + bed cooling) of the cold demand:")
    print(df.groupby(["dT_rec", "cold", "sorbent"]).sorb_share.median().unstack().round(3).to_string())
    print("median components (GJ/t) by dryer and approach, Madrid, heat pump at 241 K / LNG at 215 K:")
    m = df[(df.site == "Madrid") & (((df.cold == "vcr") & (df.T_design == 241.0)) | ((df.cold == "lng") & (df.T_design == 215.0)))]
    print(m.groupby(["cold", "drying", "dT_rec"])[["cold_GJ", "air_GJ", "water_GJ", "ads_GJ", "bed_GJ"]].median()
          .round(2).to_string())
    print("air per kg CO2 by adsorbent (recovery):")
    print(df.groupby("sorbent").air_kg_per_kg.median().round(0).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    out = R.RES / "cooling_demand.csv"
    if a.summary:
        summary(pd.read_csv(out))
        raise SystemExit
    cf = configs()
    jobs = [(s, lab, n) for s in a.sites.split(",") for lab, n in sorbent_set(s, cf).items()]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(_job, jobs) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(out if a.sites == ",".join(SITES) else R.RES / "cooling_demand_test.csv", index=False)
    summary(df)
