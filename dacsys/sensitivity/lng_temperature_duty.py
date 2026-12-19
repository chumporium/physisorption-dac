"""LNG-air temperature-duty curves for the best LNG configuration per site.

For every operating hour the air-side cooling curve (sensible, condensation above the coil-1 temperature, frost below,
heat of adsorption and bed cooling at the adsorption temperature) is matched against regasifying LNG in counterflow.
The LNG flow is the smallest that keeps a minimum approach dT_min everywhere and does not heat the gas above 283 K
(the Kim et al. send-out temperature). Reported per site: LNG per tonne of CO2 against the 0.886 GJ/t basis, and the
area-weighted mean temperature difference against the 25 K LMTD of the cost model.

python -m dacsys.sensitivity.lng_temperature_duty [--sites all] -> results_dac/study5/lng_temperature_duty.csv,
lng_temperature_duty_curves.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import CoolProp.CoolProp as CP
import numpy as np
import pandas as pd

from .. import results as R

T_OUT = 283.0                         # K, natural gas leaving the regasifier (Kim et al.)
GJ_PER_T_KIM = 290.4 / 327.9          # GJ cold per t LNG in Kim et al. (1 bar, 109 -> 283 K)
LMTD_MODEL = 25.0
X_LNG = {"Methane": 0.90, "Ethane": 0.10}   # composition of Kim et al.
PRESSURES = (1.0, 30.0, 80.0)         # bar: Kim basis, low- and high-pressure send-out
DT_MIN = (5.0, 10.0)
ETA_PUMP = 0.75


def lng_table(P_bar, x=X_LNG):
    """Enthalpy (kJ/kg) against temperature (K) of the LNG at pressure P from the HP-pump outlet to 300 K.
    The pump takes saturated liquid at 1.1 bar to P with efficiency ETA_PUMP."""
    AS = CP.AbstractState("HEOS", "&".join(x))
    AS.set_mole_fractions(list(x.values()))
    AS.update(CP.PQ_INPUTS, 1.1e5, 0.0)
    h0, rho0 = AS.hmass(), AS.rhomass()
    P = P_bar * 1e5
    h_in = h0 + max(P - 1.1e5, 0.0) / rho0 / ETA_PUMP        # pump work v dP / eta (liquid nearly incompressible)
    T, h = [], []
    try:                               # subcritical: liquid, two-phase glide (PQ flash), vapour
        AS.update(CP.PQ_INPUTS, P, 0.0)
        Tb = AS.T()
        AS.update(CP.PQ_INPUTS, P, 1.0)
        Td = AS.T()
        sub = True
    except ValueError:
        sub = False
    if sub:
        AS.specify_phase(CP.iphase_liquid)          # without it the solver can jump to the vapour root
        for t in np.linspace(105.0, Tb - 0.05, 40):
            AS.update(CP.PT_INPUTS, P, t)
            T.append(t), h.append(AS.hmass())
        AS.unspecify_phase()
        for q in np.linspace(0.0, 1.0, 60):
            AS.update(CP.PQ_INPUTS, P, q)
            T.append(AS.T()), h.append(AS.hmass())
        AS.specify_phase(CP.iphase_gas)
        for t in np.linspace(Td + 0.05, 300.0, 60):
            AS.update(CP.PT_INPUTS, P, t)
            T.append(t), h.append(AS.hmass())
        AS.unspecify_phase()
    else:
        for t in np.linspace(105.0, 300.0, 400):
            try:                       # the mixture density solver fails at a few points near the pseudo-critical line
                AS.update(CP.PT_INPUTS, P, t)
            except ValueError:
                continue
            T.append(t), h.append(AS.hmass())
    T, h = np.array(T), np.array(h) / 1e3
    o = np.argsort(T)
    # the mixture solver returns a few points 1-2 kJ/kg off near the bubble line; keep h(T) monotone
    T, h = T[o], np.maximum.accumulate(h[o]) + 1e-6 * np.arange(len(o))
    T_in = float(np.interp(h_in / 1e3, h, T))
    return dict(P=P_bar, T=T, h=h, T_in=T_in, h_in=h_in / 1e3, dh_avail=float(np.interp(T_OUT, T, h)) - h_in / 1e3)


def air_curves(w, L, sb, op, n=90, n_iso=15):
    """Per operating hour: air temperature (K) against duty measured from the cold end (kJ/kg air)."""
    from ..plant import CP_AIR, H_FG, H_SUB
    from ..weather import humidity_ratio
    T0, P = w["T0"][op], w["P"][op]
    T_ads = L["T_ads"][op]
    Q_tot = (L["Q1"] + L["Q1_free"] + L["Q2"])[op]
    w0 = humidity_ratio(w["Td"][op], P)
    s = np.linspace(0.0, 1.0, n)[None, :]
    Tg = T0[:, None] - s * (T0 - T_ads)[:, None]               # warm end -> cold end
    ws = humidity_ratio(Tg, P[:, None])
    wv = np.minimum(w0[:, None], ws)
    wv = np.minimum.accumulate(wv, axis=1)                    # water only leaves the air
    dep = w0[:, None] - wv
    lat = np.where(Tg >= 276.15, H_FG, H_SUB)                 # below the coil-1 outlet (3 C) the deposit is frost
    dq_lat = np.diff(dep, axis=1) * 0.5 * (lat[:, 1:] + lat[:, :-1])
    q_warm = np.concatenate([np.zeros((len(T0), 1)), np.cumsum(CP_AIR * -np.diff(Tg, axis=1) + dq_lat, axis=1)], 1)
    q_iso = np.maximum(Q_tot - q_warm[:, -1], 0.0)            # heat of adsorption + bed cooling at T_ads
    qc = (q_warm[:, -1] + q_iso)[:, None] - q_warm             # duty from the cold end
    Ti = np.repeat(T_ads[:, None], n_iso, 1)
    qi = q_iso[:, None] * np.linspace(0.0, 1.0, n_iso)[None, :]
    T_air = np.concatenate([Ti, Tg[:, ::-1]], 1)               # cold end -> warm end
    q = np.concatenate([qi, qc[:, ::-1]], 1)
    if L.get("dT_rec") is not None:                           # recuperator / regenerators: coils see part of the span
        return air_curves_rec(L, op, Q_tot, n, n_iso)
    return T_air, q, q_warm[:, -1] + q_iso, q_iso, Q_tot


def air_curves_rec(L, op, Q_tot, n=90, n_iso=15):
    """Air curve of a train with a recuperator or reversing regenerators: only the coils exchange with the cold
    source. Coil-2 cools the air over the cold-end approach min(span, dT_rec) above T_ads and takes the heat of
    adsorption, the bed cooling and the remaining frost at T_ads; coil-1 takes its duty (sensible and condensation)
    between the coil-1 outlet (3 C) and the warmer air entering it, spread linearly in temperature. The recuperator
    or regenerator section between the coils exchanges no heat with the cold source."""
    from ..plant import CP_AIR
    T_ads = L["T_ads"][op]
    c_app = np.minimum(L["span"][op], L["dT_rec"])
    Q2 = L["Q2"][op]
    Q1 = (L["Q1"] + L["Q1_free"])[op]
    q_iso = np.maximum(Q2 - CP_AIR * c_app, 0.0)
    n2, n1 = n // 3, n - n // 3 - 2
    T_c1 = 276.15
    s2 = np.linspace(0.0, 1.0, n2)[None, :]
    s1 = np.linspace(0.0, 1.0, n1)[None, :]
    T_air = np.concatenate([np.repeat(T_ads[:, None], n_iso, 1), T_ads[:, None] + s2 * c_app[:, None],
                            np.stack([T_ads + c_app + 1e-3, np.full_like(T_ads, T_c1)], 1),
                            T_c1 + 1e-3 + s1 * (Q1 / CP_AIR)[:, None]], 1)
    q = np.concatenate([q_iso[:, None] * np.linspace(0.0, 1.0, n_iso)[None, :],
                        q_iso[:, None] + s2 * (Q2 - q_iso)[:, None],
                        np.repeat(Q2[:, None], 2, 1),
                        Q2[:, None] + s1 * Q1[:, None]], 1)
    T_air = np.maximum.accumulate(T_air, axis=1)              # monotonic for the matching (coil-1 above coil-2)
    return T_air, q, Q2 + Q1, q_iso, Q_tot


def match(T_air, q, Q, lng, dT_min):
    """Smallest LNG flow (kg/kg air) per hour, LNG temperature along the exchanger and the area integral."""
    h_air_lim = np.interp(T_air - dT_min, lng["T"], lng["h"]) - lng["h_in"]
    with np.errstate(divide="ignore", invalid="ignore"):
        m_pinch = np.nanmax(np.where(h_air_lim > 1e-6, q / h_air_lim, np.where(q > 1e-9, np.inf, 0.0)), axis=1)
    m = np.maximum(m_pinch, Q / lng["dh_avail"])
    T_L = np.interp(lng["h_in"] + q / m[:, None], lng["h"], lng["T"])
    dT = np.maximum(T_air - T_L, 1e-3)
    inv = 1.0 / dT
    area = np.sum(np.diff(q, axis=1) * 0.5 * (inv[:, 1:] + inv[:, :-1]), axis=1)   # integral dq/dT (kJ/kg / K)
    return m, m_pinch > Q / lng["dh_avail"], T_L, area


def _job(site, dts=None):
    from .. import climate_sites as cs
    from .. import plant, prisma, study5
    from ..levers import Case, with_
    study5.register()
    prisma.register()
    d, _ = R.load()
    x = R.db_best(d, lng=True).loc[site]
    case = with_(Case(site=site), sorbent=x.sorbent, drying=x.drying, cold=x.cold)
    w = cs.load(site)
    dT_rec = None if pd.isna(x.dT_rec) else float(x.dT_rec)
    r = plant.evaluate(case, w, T_list=[float(x.T_design)], dT_list=[dT_rec], keep_op=True)
    L, op = r["L"], r["op"] & r["L"]["chilled"]
    T_air, q, Q, q_iso, Q_mod = air_curves(w, L, r["sb"], op)
    co2 = L["co2"][op]
    rows, curves = [], []
    ip = int(np.argmax(Q))                                    # design (peak-duty) hour
    im = int(np.argmin(np.abs(Q - np.median(Q))))             # median-duty hour
    for P in PRESSURES:
        lng = lng_table(P)
        for dtm in (dts or DT_MIN):
            m, bind, T_L, area = match(T_air, q, Q, lng, dtm)
            t_lng = m.sum() / co2.sum()                        # t LNG per t CO2 over the operating hours
            rows.append(dict(site=site, sorbent=x.sorbent, drying=x.drying, T_design=x.T_design, P_bar=P, dT_min=dtm,
                             T_lng_in=lng["T_in"], GJ_per_t_avail=lng["dh_avail"] / 1e3,
                             cold_GJ=Q.sum() / co2.sum() / 1e3, cold_GJ_model=Q_mod.sum() / co2.sum() / 1e3,
                             iso_share=q_iso.sum() / Q.sum(),
                             t_lng=t_lng, t_lng_model=Q_mod.sum() / co2.sum() / 1e3 / GJ_PER_T_KIM,
                             GJ_per_t_used=Q.sum() / m.sum() / 1e3, pinch_share=float(bind.mean()),
                             dT_eff_peak=Q[ip] / area[ip], dT_eff_median=Q[im] / area[im],
                             dT_eff_duty=Q.sum() / area.sum(),
                             area_ratio=area.max() / (Q.max() / LMTD_MODEL), T_amb_peak=w["T0"][op][ip],
                             hours=int(op.sum())))
            if dtm == 10.0:
                for lab, i in (("peak", ip), ("median", im)):
                    curves.append(pd.DataFrame(dict(site=site, P_bar=P, hour=lab, q=q[i], T_air=T_air[i], T_lng=T_L[i])))
    return rows, (pd.concat(curves) if curves else pd.DataFrame())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Madrid,Singapore,Yakutsk")
    ap.add_argument("--workers", type=int, default=3)
    # minimum LNG-air approach of an intermediate-fluid stack (two loops), e.g. --dtmin 20,40 -> _loop file
    ap.add_argument("--dtmin", default="")
    a = ap.parse_args()
    sites = R.ORDER if a.sites == "all" else a.sites.split(",")
    dts = tuple(float(v) for v in a.dtmin.split(",")) if a.dtmin else None
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(_job, sites, [dts] * len(sites)))
    df = pd.DataFrame([r for o in out for r in o[0]])
    cv = pd.concat([o[1] for o in out if len(o[1])]) if any(len(o[1]) for o in out) else pd.DataFrame()
    tag = ("" if a.sites == "all" else "_test") + ("_loop" if dts else "")
    df.to_csv(R.RES / f"lng_temperature_duty{tag}.csv", index=False)
    cv.to_csv(R.RES / f"lng_temperature_duty_curves{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())
