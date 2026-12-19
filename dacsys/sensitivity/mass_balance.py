"""CO2, N2 and H2O balances of the headline configurations.

For each site and headline configuration (best design and dispatch from plant.evaluate), the operating hours are
summed per tonne of CO2 product:
  air      : air processed
  CO2      : fed with the air, not captured (1 - eta_cap), vented in the vacuum and intermediate heating steps (from
             the TVSA cycle run at the hourly loading), product; the cyclic CO2 balance of the cycle (uptake from the
             feed against product + vented, 1 = closed) and the capture balance (product + vented against eta_cap x fed)
  N2       : co-desorbed into the product (from the TVSA/IAST purity)
  H2O      : in the air, removed by the coils (condensate, frost), frozen out in the regenerators (sublimed back into
             the exhaust), adsorbed on the silica guard bed, reaching the adsorbent, and desorbed with the CO2 (two-zone
             bed); closure = (removed + reaching the adsorbent) / in the air; with the wet-zone fraction of the bed and
             the humid / dry working capacity
python -m dacsys.sensitivity.mass_balance [--workers N] -> results_dac/study5/mass_balance.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .. import results as R
from .vacuum_pump_cost import configs

M_N2 = 28.01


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
    rows = []
    for name, (sorb, dry, cold, extra) in cfg.items():
        case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **extra)
        r = plant.evaluate(case, w, res, keep_op=True)
        row = dict(site=site, config=name, sorbent=sorb, drying=dry, cold=cold, status=r["status"])
        if r["status"] != "ok":
            rows.append(row)
            continue
        L, op, sb = r["L"], r["op"], r["sb"]
        p = case.prm
        co2 = L["co2"][op]                                   # kg product / kg air
        tot = co2.sum()
        per = lambda x: float(np.asarray(x)[op].sum() / tot) if np.ndim(x) else float(x * op.sum() / tot)  # noqa: E731
        x_co2 = p.x_co2_ppm * 1e-6 * plant.M_CO2 / 28.96
        fed = x_co2 * op.sum() / tot
        captured = p.eta_cap * fed
        pur = np.clip(L["purity"][op], 1e-6, 1.0)
        n2 = float(((1.0 - pur) / pur * M_N2 / plant.M_CO2 * co2).sum() / tot)
        vented = float((L["vent_ratio"][op] * co2).sum() / tot)
        h2o = dict(h2o_air=per(L["w0"]), h2o_coils=per(L["cond"] + L["frost"]), h2o_frost=per(L["frost"]),
                   h2o_freezeout=per(L["frz"]), h2o_silica=per(L["sil"]), h2o_to_bed=per(L["w_feed"]))
        row.update(T_design=r["T_design"], p_des=r["p_des"], hours=int(op.sum()),
                   air_t=float(op.sum() / tot), co2_fed=fed, co2_escaped=fed - captured,
                   co2_vented=vented, recovery=1.0 / (1.0 + vented), capture_balance=(1.0 + vented) / captured,
                   cycle_closure=float((L["closure"][op] * co2).sum() / tot),
                   h2o_closure=(h2o["h2o_coils"] + h2o["h2o_freezeout"] + h2o["h2o_silica"] + h2o["h2o_to_bed"])
                   / h2o["h2o_air"],
                   purity=float((pur * co2).sum() / tot), n2_product=n2,
                   **h2o, h2o_product=per(L["m_w"]) if sb.twozone else float(sb.water_ratio),
                   r_w_molmol=float((L["r_w"][op] * co2).sum() / tot),
                   wet_zone=float((L["alpha"][op] * co2).sum() / tot),
                   wcap_mmolg=r["wcap_mmolg"])
        rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sites", default="all")
    a = ap.parse_args()
    cf = configs()
    sites = R.ORDER if a.sites == "all" else a.sites.split(",")
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(_job, [(s, cf[s]) for s in sites]) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(R.RES / ("mass_balance.csv" if a.sites == "all" else "mass_balance_test.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["air_t", "co2_fed", "co2_escaped", "co2_vented", "recovery", "capture_balance", "cycle_closure", "purity",
            "n2_product", "h2o_closure", "h2o_air",
            "h2o_coils", "h2o_freezeout", "h2o_silica", "h2o_to_bed", "h2o_product", "wet_zone", "wcap_mmolg"]
    print(df[df.status == "ok"].groupby("config")[cols].median().round(3).T.to_string())
    print(df[df.site == "Madrid"].set_index("config")[cols].round(3).T.to_string())
