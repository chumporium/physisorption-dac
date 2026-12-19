"""Representative heat-exchanger designs for the headline cases.

The plant model sizes every air-side exchanger from its duty with one overall coefficient (coils and LNG exchangers
U_coil, recuperators U_air) and prices it per UA (NETL dry-cooler correlation, x f_cryo below 227 K or with LNG).
Here the design-hour duties of the headline cases are turned into geometries with standard correlations, so the
assumed U and pressure drops can be checked against area, frost tolerance and installed cost:
  coils (condensing coil-1, chilling coil-2, LNG-air exchanger): finned tubes, triangular pitch, Briggs and Young heat
     transfer and Robinson and Briggs friction (the standard air-cooled-exchanger set, Kraus et al. 2001; Serth 2007),
     annular fin efficiency after Schmidt; wide fin spacing on frosting coils; frost-blockage time with a frost density of
     150 kg/m3 (Hoffenbecker et al. 2005) and 75 kg/m3
  recuperator and reversing regenerators: brazed aluminium plate-fin, offset strip fins (Manglik and Bergles 1995),
  counterflow,
     symmetric streams; ice frozen out in the regenerator passages over one switching period (same frost
     density; switching every 2-15 min, EIGA Doc 147/22)
python -m dacsys.sensitivity.heat_exchanger_design [--sites Madrid] -> results_dac/study5/heat_exchanger_design.csv"""
import argparse

import numpy as np
import pandas as pd

from .. import results as R
from .vacuum_pump_cost import configs

CP = 1006.0                                   # J/kg K
PR = 0.71


def air(T, P=1.013e5):
    mu = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
    k = 0.0241 * (T / 273.15) ** 0.81
    return P / (287.05 * T), mu, k


# ------------------------------------------------------------------ finned-tube coil
FT = dict(Dr=25.4e-3, Df=57.2e-3, t=0.4e-3, Pt=60.3e-3, Di=22.0e-3, k_fin=200.0)   # 1 in tube, 2.25 in fins (Al)


def finned_tube(Q, lmtd, T, fins_per_m, v_face=2.5, h_i=1500.0, g=FT, t=None):
    """Coil for duty Q (W per kg/s air) at log-mean difference lmtd (K), mean air temperature T (K). Briggs and Young
    hold for Re 1100-18000, fin gap / height 0.13-0.63 and gap / thickness 1-6.6 (thicker fins on wide-pitch coils)."""
    rho, mu, k = air(T)
    Dr, Df, Pt = g["Dr"], g["Df"], g["Pt"]
    t = g["t"] if t is None else t
    l = (Df - Dr) / 2.0
    s = 1.0 / fins_per_m - t                                     # gap between fins
    a_min = Pt - Dr - 2.0 * l * t * fins_per_m                   # free flow width per tube and m of tube
    G = rho * v_face * Pt / a_min
    Re = Dr * G / mu
    h = 0.134 * Re ** 0.681 * PR ** (1 / 3) * (s / l) ** 0.2 * (s / t) ** 0.1134 * k / Dr
    A_fin = 2.0 * np.pi / 4.0 * (Df ** 2 - Dr ** 2) * fins_per_m           # m2 per m of tube
    A_o = A_fin + np.pi * Dr * (1.0 - fins_per_m * t)
    m = np.sqrt(2.0 * h / (g["k_fin"] * t))
    phi = (l + t / 2.0) * (1.0 + 0.35 * np.log(Df / Dr))
    eta_f = np.tanh(m * phi) / (m * phi)
    eta_o = 1.0 - A_fin / A_o * (1.0 - eta_f)
    A_i = np.pi * g["Di"]
    U = 1.0 / (1.0 / (eta_o * h) + A_o / (A_i * h_i))           # outside-area basis
    A = Q / (U * lmtd)                                           # m2 per kg/s air
    face = 1.0 / (rho * v_face)                                  # m2 face per kg/s air
    a_row = A_o / Pt                                             # m2 outside area per m2 face per row
    rows = A / (face * a_row)
    # Robinson and Briggs, dP = 2 f N G^2 / rho (Wolverine Engineering Data Book III, eqs 4.13-4.14; Mon 2003, Table D.6,
    # Eu = 18.93 ... with Eu = dP / (rho u_max^2) per row; Rohsenow et al. 1987, p. 4-237); equilateral layout: Pt / Pd = 1
    f = 9.465 * Re ** -0.316 * (Pt / Dr) ** -0.927
    dP = 2.0 * f * np.ceil(rows) * G ** 2 / rho
    return dict(U=U, A=A, rows=rows, dP=dP, eta_fin=eta_f, h_o=h, face_m2=face, Re=Re, gap_mm=s * 1e3, a_o=A_o,
                s_l=s / l, s_t=s / t)


def frost_hours(frost_kg_per_kg, A, gap, rho_frost=150.0, block=0.5):
    """Hours until frost on both fin faces fills `block` of the fin gap (frost per kg air, A m2 per kg/s air)."""
    m2 = frost_kg_per_kg / max(A, 1e-9)                          # kg/s/m2
    return block * gap / 2.0 * rho_frost / max(m2, 1e-15) / 3600.0


# ------------------------------------------------------------------ plate-fin, offset strip fins
PF = dict(h=9.5e-3, s=1.5e-3, t=0.2e-3, ls=3.2e-3, plate=1.0e-3, k_fin=170.0)


def osf(Re, g=PF):
    a, d, y = g["s"] / g["h"], g["t"] / g["ls"], g["t"] / g["s"]
    j = 0.6522 * Re ** -0.5403 * a ** -0.1541 * d ** 0.1499 * y ** -0.0678 * (
        1 + 5.269e-5 * Re ** 1.34 * a ** 0.504 * d ** 0.456 * y ** -1.055) ** 0.1
    f = 9.6243 * Re ** -0.7422 * a ** -0.1856 * d ** 0.3053 * y ** -0.2659 * (
        1 + 7.669e-8 * Re ** 4.429 * a ** 0.920 * d ** 3.767 * y ** 0.236) ** 0.1
    return j, f


def plate_fin(ntu, T, dP_target, g=PF):
    """Counterflow two-stream plate-fin exchanger, NTU per stream, both streams 1 kg/s air; mass velocity chosen so
    that the core pressure drop per pass equals dP_target."""
    rho, mu, k = air(T)
    s, h, t, ls = g["s"], g["h"], g["t"], g["ls"]
    Dh = 4.0 * s * h * ls / (2.0 * (s * ls + h * ls + t * h) + t * s)
    beta = 4.0 / Dh * (s * h / ((s + t) * h))                    # m2 heat-transfer surface per m3 of passage volume
    out = None
    for G in np.geomspace(0.5, 20.0, 400):
        Re = G * Dh / mu
        j, f = osf(Re, g)
        hc = j * G * CP / PR ** (2 / 3)
        mf = np.sqrt(2.0 * hc / (g["k_fin"] * t))
        lf = h / 2.0
        eta_f = np.tanh(mf * lf) / (mf * lf)
        fin_share = (h - t) / (h - t + s)                         # fin area / total (approx.)
        eta_o = 1.0 - fin_share * (1.0 - eta_f)
        A_s = 2.0 * ntu * CP / (eta_o * hc)                       # m2 per stream (symmetric: UA = eta h A_s / 2)
        A_free = 1.0 / G
        L = A_s * Dh / (4.0 * A_free)
        dP = f * 4.0 * L / Dh * G ** 2 / (2.0 * rho)
        if dP > dP_target:
            break
        out = dict(G=G, Re=Re, h=hc, U_stream=eta_o * hc / 2.0, A_stream=A_s, A_total=2 * A_s, L=L, dP=dP,
                   A_free=A_free, Dh=Dh, eta_fin=eta_f)
    return out


def ice_blockage(frz_kg_per_kg, A_stream, t_switch, gap, rho_ice=150.0, cold_share=0.5):
    """Share of the passage gap filled with ice in one switching period (ice deposited over the colder share of the
    surface, both faces)."""
    m2 = frz_kg_per_kg / (A_stream * cold_share)                  # kg/s/m2
    return 2.0 * m2 * t_switch / rho_ice / gap


def design(site, cfg):
    from .. import climate_sites as cs
    from .. import plant, prisma, sorbents, study5
    from ..levers import Case, Prm, with_
    study5.register()
    prisma.register()
    sorbents.register(sorbents.parametric("PO:Q55_KH0.1", 0.1, 55.0, 4.0, S_N2_298=20000.0, cost=10.0, water="phob"))
    w = cs.load(site)
    res = plant.resources(w, Prm())
    rows = []
    for name, (sorb, dry, cold, extra) in cfg.items():
        if cold == "ambient":
            continue
        case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **extra)
        r = plant.evaluate(case, w, res, keep_op=True)
        if r["status"] != "ok":
            continue
        L, op, p = r["L"], r["op"], case.prm
        pk = lambda x: plant._peak(x, op)                         # noqa: E731
        Q1p, Q2p = pk(L["Q1"]) * 1e3, pk(L["Q2_air"]) * 1e3        # W per kg/s air (coil-2: air-side load)
        lm1, lm2 = plant.coil_lmtd(case)                          # LNG: coil-1 on a brine loop above 0 C
        T_des = r["T_design"]
        base = dict(site=site, config=name, sorbent=sorb, drying=dry, cold=cold, T_design=T_des, dT_rec=r["dT_rec"],
                    hours=int(op.sum()))
        f_cryo = p.f_cryo_installed
        cua = p.hx_cost_ua                                         # $ per W/K installed, carbon steel
        # coil-1: condensing coil at the warm end (wet, 10 fins per inch)
        if Q1p > 0:
            c1 = finned_tube(Q1p, lm1, 285.0, 394.0)
            rows.append(dict(base, unit="coil-1 (condensing)", Q_kW=Q1p / 1e3, U_model=p.U_coil * 1e3,
                             A_model=Q1p / (p.U_coil * 1e3 * lm1), U=c1["U"], A=c1["A"], rows=c1["rows"],
                             dP=c1["dP"], dP_model=p.dP_coil, gap_mm=c1["gap_mm"],
                             cost_per_m2=cua * c1["U"], cost_model_per_m2=cua * p.U_coil * 1e3))
        # coil-2: chilling / LNG coil at T_ads, frosting: 4 fins per inch; frost of the design hour
        # mean air temperature in coil-2: from the recuperator outlet (T_ads + approach) or the coil-1 outlet to T_ads
        T_in2 = T_des + r["dT_rec"] if r["dT_rec"] == r["dT_rec"] else 273.15 + p.T_coil1
        T2 = (T_des + T_in2) / 2.0
        c2 = finned_tube(Q2p, lm2, T2, 157.0, v_face=2.0, t=1.0e-3)
        frost_pk = pk(L["frost"])
        rows.append(dict(base, unit="coil-2 (chilling" + (", LNG)" if cold == "lng" else ")"), Q_kW=Q2p / 1e3,
                         U_model=p.U_coil * 1e3, A_model=Q2p / (p.U_coil * 1e3 * lm2), U=c2["U"], A=c2["A"],
                         rows=c2["rows"], dP=c2["dP"], dP_model=p.dP_coil, gap_mm=c2["gap_mm"],
                         frost_g_per_kg=frost_pk * 1e3,
                         frost_h_150=frost_hours(frost_pk, c2["A"], c2["gap_mm"] / 1e3, 150.0),
                         frost_h_75=frost_hours(frost_pk, c2["A"], c2["gap_mm"] / 1e3, 75.0),
                         cost_per_m2=cua * c2["U"] * (f_cryo if cold == "lng" else 1.0),
                         cost_model_per_m2=cua * p.U_coil * 1e3 * (f_cryo if cold == "lng" else 1.0)))
        # recuperator or reversing regenerators
        if r["dT_rec"] == r["dT_rec"]:                              # not NaN: recuperation used
            ntu = max(float(np.percentile(L["ntu_rec"][op], 95)), 0.0)    # as plant.process_capex
            T_m = (285.0 + (T_des or 260.0)) / 2.0
            regen = dry == "freeze"
            dPt = p.dP_regen if regen else p.dP_recup
            pf = plate_fin(ntu, T_m, dPt)
            frz_pk = pk(L["frz"])
            f_rec = f_cryo if (T_des or 400.0) < 227.15 else 1.0
            a_model = ntu * CP / (p.U_air * 1e3) * (p.reg_area_factor if regen else 1.0)
            row = dict(base, unit="reversing regenerator" if regen else "recuperator", NTU=ntu, U_model=p.U_air * 1e3,
                       A_model=a_model, U=pf["U_stream"], A=pf["A_stream"], A_total=pf["A_total"], L_flow=pf["L"],
                       dP=pf["dP"], dP_model=dPt, G=pf["G"], gap_mm=PF["s"] * 1e3,
                       cost_per_m2=cua * pf["U_stream"] * f_rec, cost_model_per_m2=cua * p.U_air * 1e3 * f_rec)
            if regen:
                row.update(frz_g_per_kg=frz_pk * 1e3,
                           block_5min=ice_blockage(frz_pk, pf["A_stream"], 300.0, PF["s"]),
                           block_15min=ice_blockage(frz_pk, pf["A_stream"], 900.0, PF["s"]))
            rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="Madrid,Singapore,Kiruna")
    a = ap.parse_args()
    cf = configs()
    rows = [r for s in a.sites.split(",") for r in design(s, cf[s])]
    df = pd.DataFrame(rows)
    df.to_csv(R.RES / "heat_exchanger_design.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print(df.round(3).to_string())
