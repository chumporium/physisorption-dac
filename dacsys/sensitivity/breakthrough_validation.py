"""Check of the mass-transfer model against measured CO2 breakthrough curves at DAC concentration, and the speed of the
thermal front against the concentration front.

Data: Wilson, iScience 25 (2022) 105564, Fig. 4 (Na-X, Siliporite Nitroxy 5, 0.6 mm pellets, 9.5 g in a 1.09 cm x 14.5 cm
column, 2500 sccm of dried outdoor air, 390-461 ppm CO2, 1.20-1.29 atm, -58 to 20 C). The curve times were digitised from
the published figure. The stated mass, flow and capacities place the fronts
12-35 % earlier than measured (sccm reference and activated mass not stated), so the absolute position is not tested;
the stoichiometric time is taken from the measured curve (t_50) and the model predicts the spread of the front,
(t_95 - t_05) / t_50, which depends only on the number of transfer units N = k_LDF t_st.

Model: the Glueckauf coefficient of kinetics.py (film + macropore diffusion with the pore data of Hu et al. 2014 used for
all adsorbents), linear isotherm (Anzelius), no axial dispersion. Both simplifications broaden the predicted front
relative to a favourable isotherm, so a predicted spread at or above the measured one is the conservative direction.
python -m dacsys.sensitivity.breakthrough_validation -> results_dac/study5/breakthrough_validation.csv"""
import numpy as np
import pandas as pd
from scipy import optimize

from .. import kinetics as K
from .. import results as R
from ..levers import Prm

# datasets: name, adsorbent, bead diameter (m), column ID (m), bed length (m), mass (kg), bed void, sccm, P (atm),
# runs [(T C, C0 ppm, t05, t50, t95 h, stated uptake mmol/g)]; digitised times
DATA = [
    # Wilson PhD thesis, U. Ottawa 2020: Honeywell UOP APG-III (air prepurification Na-X), 8x12 mesh beads (1.7-2.4 mm),
    # 30 cm x 1.09 cm, void 0.4 (Table AII.5), 20 g (Ch. 2), 2500 sccm, 1.25 atm; Fig. 3.7 certified air 383 ppm 20 C
    # (vector curve), Fig. 2.3 dried outdoor air 23.5 C
    ("APG-III, 383 ppm (thesis Fig. 3.7)", 2.0e-3, 1.09e-2, 0.30, 20e-3, 0.40, 2500.0, 1.25, [(20, 383, 2.27, 3.23, 4.16, 0.44)]),
    ("APG-III, outdoor air (thesis Fig. 2.3)", 2.0e-3, 1.09e-2, 0.30, 20e-3, 0.40, 2500.0, 1.25, [(23.5, 420, 2.25, 2.72, 3.42, 0.42)]),
    # Wilson, iScience 25 (2022) 105564, Fig. 4: Nitroxy 5 Na-X 0.6 mm pellets, 9.5 g, 14.5 cm x 1.09 cm, void not given
    ("Nitroxy 5, outdoor air (iScience 2022 Fig. 4)", 0.6e-3, 1.09e-2, 0.145, 9.5e-3, None, 2500.0, 1.25,
     [(20, 460, 0.93, 1.37, 1.5, 0.30), (0, 422, 2.21, 2.76, 3.01, 0.65), (-19, 400, 3.92, 4.7, 5.2, 1.1),
      (-37, 440, 6.2, 7.7, 8.3, 1.9), (-58, 390, 8.9, 10.3, 11.4, 2.5)]),
]
CP_AIR, CP_ZEO = 1006.0, 880.0


def spread(N):
    """(t95 - t05) / t50 of the Anzelius curve with N transfer units."""
    f = lambda tau, c: K.anzelius_escape(N, [tau])[0] - c  # noqa: E731
    t = [optimize.brentq(f, 1e-6, 20.0, args=(c,)) for c in (0.05, 0.5, 0.95)]
    return (t[2] - t[0]) / t[1], t[1]


def simulate(u, L, eps, rho_b, c0, k, iso, t_end, nz=400):
    """Outlet c/c0 against time of an initially clean bed: plug flow, solid-phase LDF q_t = k (q*(c) - q) with a
    non-linear isotherm q*(c) (mol/kg, c mol/m3), gas hold-up included (method of lines, upwind, BDF)."""
    from scipy.integrate import solve_ivp
    from scipy.sparse import diags, bmat
    dz = L / nz

    def rhs(t, y):
        c, q = y[:nz], y[nz:]
        cin = np.concatenate([[c0], c[:-1]])
        qt = k * (iso(np.maximum(c, 0.0)) - q)
        ct = (-u * (c - cin) / dz - rho_b * qt) / eps
        return np.concatenate([ct, qt])

    one = diags([np.ones(nz), np.ones(nz - 1)], [0, -1])
    sp = bmat([[one, diags(np.ones(nz))], [diags(np.ones(nz)), diags(np.ones(nz))]])
    ts = np.linspace(0.0, t_end, 2001)
    r = solve_ivp(rhs, (0.0, t_end), np.zeros(2 * nz), method="BDF", t_eval=ts, jac_sparsity=sp, rtol=1e-6,
                  atol=1e-9)
    return r.t, r.y[nz - 1] / c0


def times(t, x):
    """t05, t50, t95 from a monotone breakthrough curve."""
    return [float(np.interp(v, np.maximum.accumulate(x), t)) for v in (0.05, 0.5, 0.95)]


def n_from_spread(s):
    return optimize.brentq(lambda n: spread(n)[0] - s, 5.0, 5000.0)


def run(ds, d_p=None, eps_bed=None, std_T=273.15):
    name, dp0, D_COL, L_COL, MASS, eps0, FLOW_SCCM, P_ATM, runs = ds
    D_P = d_p or dp0
    eps_bed = eps_bed or eps0 or 0.37
    p = Prm(kinetics="ldf", contactor="beads", d_pellet=D_P, eps_bed=eps_bed)
    A = np.pi * D_COL ** 2 / 4
    rho_b = MASS / (A * L_COL)                                   # kg/m3 bed (as packed)
    rho_pel = rho_b / (1 - eps_bed)
    rows = []
    for Tc, c0, t05, t50, t95, q420 in runs:
        T, P = Tc + 273.15, P_ATM * 101325.0
        u = FLOW_SCCM * 1e-6 / 60 * (T / std_T) * (101325.0 / P) / A        # superficial, m/s
        c = c0 * 1e-6 * P / (8.314 * T)                                      # mol/m3
        t_st = t50 * 3600.0                                                   # from the curve
        q_curve = t_st * u * c / (rho_b * L_COL)                              # mol/kg that places the front at t50
        K_pel = rho_pel * q_curve / c
        mu, Dm = K.air_props(T, P)
        rho_g = P * K.M_AIR / (8.314 * T)
        g = dict(kind="beads", d=D_P)
        kf = K.film(g, u, L_COL, mu, rho_g, Dm)
        De = p.eps_macro * (1 / (1 / Dm + 1 / (p.d_pore / 3 * np.sqrt(8 * 8.314 * T / (np.pi * K.M_CO2))))) / p.tau_pellet
        Rp = D_P / 2
        film_t, pore_t = (Rp / 3) / kf, Rp ** 2 / (15 * De)
        k = 1.0 / ((p.eps_macro + K_pel) * (film_t + pore_t))
        N = k * t_st
        s_mod, _ = spread(N)
        s_meas = (t95 - t05) / t50
        N_fit = n_from_spread(s_meas)
        # thermal front: u_T / u_c = (rho_g cp_g) / (rho_b cp_s) * (rho_b q / c), bed only (no wall)
        ratio_T = (rho_g * CP_AIR) / (rho_b * CP_ZEO) * (rho_b * q_curve / c)
        rows.append(dict(data=name, d_mm=1e3 * D_P, eps_bed=eps_bed, T_C=Tc, c0_ppm=c0, u_cm_s=100 * u, t50_h=t50,
                         q_curve=q_curve, q_stated=q420, q_ratio=q_curve / q420, K_pel=K_pel, kf=kf, De=De,
                         film_share=film_t / (film_t + pore_t), k_ldf=k, N_model=N, spread_meas=s_meas,
                         spread_model=s_mod, N_fit=N_fit, k_fit=N_fit / t_st, k_ratio=k / (N_fit / t_st),
                         De_fit_ratio=(N_fit / t_st) / k, thermal_ratio=ratio_T))
    return pd.DataFrame(rows)


def run_nl(ds, d_p=None, linear=False, fit=True):
    """As run(), with the isotherm shape of the 13X model of this study (two-site Langmuir, sorbents '13X') scaled to
    the capacity that places the front at t50; the LDF coefficient is that of the model (chord K at c0)."""
    from .. import sorbents as S
    name, dp0, D_COL, L_COL, MASS, eps0, FLOW_SCCM, P_ATM, runs = ds
    D_P = d_p or dp0
    eps_bed = eps0 or 0.37
    sb = S.get("13X")
    rows = []
    base = run(ds, d_p=d_p)
    for (Tc, c0ppm, t05, t50, t95, q420), b in zip(runs, base.itertuples()):
        T, P = Tc + 273.15, P_ATM * 101325.0
        A = np.pi * D_COL ** 2 / 4
        rho_b = MASS / (A * L_COL)
        u = b.u_cm_s / 100
        c0 = c0ppm * 1e-6 * P / (8.314 * T)

        def q13(c):
            p_bar = c * 8.314 * T / 1e5
            return sum(qs * np.exp(a + E / (8.314e-3 * T)) * p_bar / (1 + np.exp(a + E / (8.314e-3 * T)) * p_bar)
                       for qs, a, E in sb.sites)

        scale = b.q_curve * 1.0 / q13(c0)                    # mol/kg
        iso = (lambda c: b.q_curve * c / c0) if linear else (lambda c: scale * q13(c))
        t_end = 3.0 * t50 * 3600

        def sp(f):
            t, x = simulate(u, L_COL, eps_bed, rho_b, c0, f * b.k_ldf, iso, t_end)
            a5, a50, a95 = times(t, x)
            return (a95 - a5) / a50, a50
        s_mod, t50_mod = sp(1.0)
        s_meas = (t95 - t05) / t50
        f_fit = optimize.brentq(lambda f: sp(f)[0] - s_meas, 0.2, 60.0, xtol=0.01) if fit else np.nan
        rows.append(dict(data=name, d_mm=1e3 * D_P, T_C=Tc, linear=linear, slope=float(
            np.log(q13(1.01 * c0) / q13(c0)) / np.log(1.01)), spread_meas=s_meas, spread_model_nl=s_mod,
            t50_model_h=t50_mod / 3600, t50_meas_h=t50, k_model=b.k_ldf, k_factor_fit=f_fit))
    return pd.DataFrame(rows)


def main_nl():
    out = []
    for ds in DATA:
        out.append(run_nl(ds))
        if ds[1] == 2.0e-3:
            out += [run_nl(ds, d_p=1.7e-3), run_nl(ds, d_p=2.4e-3)]
    df = pd.concat(out)
    df.to_csv(R.RES / "breakthrough_validation_nl.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    import sys
    if "--nl" in sys.argv:
        main_nl()
        raise SystemExit
    pd.set_option("display.width", 250)
    out = []
    for ds in DATA:
        out.append(run(ds))
        if ds[1] == 2.0e-3:                     # 8x12 mesh: 1.7-2.4 mm
            out += [run(ds, d_p=1.7e-3), run(ds, d_p=2.4e-3)]
        if ds[5] is None:                       # void not given
            out += [run(ds, eps_bed=0.33), run(ds, eps_bed=0.40)]
    df = pd.concat(out)
    df.to_csv(R.RES / "breakthrough_validation.csv", index=False)
    print(df.round(4).to_string(index=False))
