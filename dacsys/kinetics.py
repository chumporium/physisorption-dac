"""Mass-transfer-limited adsorption step.

Contactor (Prm.contactor):
  "beads" (base): packed multi-tubular column, pellets in tubes (PrISMa, Charalambous et al. 2024), Wakao-Funazkri film
      coefficient, Ergun pressure drop.
  "monolith" (sensitivity): 100 cpsi monolith of Stampi-Bombelli and Mazzotti (IECR 2024), cell pitch 2.5 mm and walls of
      0.3 or 1.8 mm, the walls of the same macroporous adsorbent as the beads. CO2 diffuses into the wall from both faces
      (slab of half-thickness l). Laminar channel flow: Sherwood number for developing flow in square channels, pressure
      drop dP = 28.45 mu (u / eps) L / w1^2 (f Re = 56.9).

Linear driving force (LDF) with the Glueckauf coefficient for external film and pore diffusion in series,
    1 / k_LDF = (eps_p + K) [film + pore],   film = l / k_f,   pore = l^2 / (3 D_e) (slab) or R_p^2 / (15 D_e) (sphere),
with l = volume / external surface of the adsorbent (wall half-thickness, or R_p / 3), K = rho_pel dq / c the chord of
the isotherm over the cycle (working capacity dq, mol/kg, against the feed concentration c; a cyclic bed starts at the
residual loading), D_e = eps_p D_p / tau_p and D_p from molecular and Knudsen diffusion in series (Bosanquet), with the
macropore void, tortuosity and pore size measured on commercial 13X beads (Hu et al., Adsorption 2014). The
pore resistance in gas-phase units, l / (3 D_e), does not depend on K, as found for pore-controlled uptake at 400 ppm
(Stampi-Bombelli et al. 2024, k proportional to c / q*).

Fixed bed with a linear isotherm (Anzelius / Thomas solution): N = k_LDF t_st transfer units, t_st the stoichiometric
time. A step of theta t_st captures on average the fraction eta of the CO2 fed when theta = theta(N, eta); the bed is then
loaded to eta theta of its working capacity. The contactor geometry is fixed for the plant: the residence time
Lambda = L / u is chosen once (least sorbent inventory over the hours, or a fixed N at the median hour, Prm.ldf_N), and
the transfer units of each hour follow from it. The adsorption step is at least as long as heating plus cooling (two
beds per train); the cycle is at least 3600 / max_cycles_per_h s (valve timing; the bed holds in between). A
favourable isotherm gives a sharper front than the linear one, so the step times are conservative.

The pressure drop (Prm.dP_contactor) fixes the velocity for a given L / u. The heat of adsorption is carried out of the
bed by the air (the thermal front moves far ahead of the CO2 front), so the bed runs warmer than the feed by
eta x_CO2 Q_st / c_p,air.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import integrate, optimize, special

R_GAS = 8.314
M_AIR = 28.96e-3
M_CO2 = 44.01e-3


def anzelius_escape(N: float, tau) -> np.ndarray:
    """Outlet / inlet concentration of a linear-isotherm LDF bed (Anzelius), N transfer units, tau = t / t_st."""
    tau = np.atleast_1d(np.asarray(tau, float))
    out = np.empty_like(tau)
    for i, t in enumerate(tau):
        y = N * t
        f = lambda xi: np.exp(-y - xi + 2.0 * np.sqrt(y * xi)) * special.i0e(2.0 * np.sqrt(y * xi))  # noqa: E731
        out[i] = 1.0 - integrate.quad(f, 0.0, N, limit=200)[0]
    return np.clip(out, 0.0, 1.0)


def mean_capture(N: float, theta: float) -> float:
    tau = np.linspace(0.0, theta, 121)
    return 1.0 - np.trapezoid(anzelius_escape(N, tau), tau) / theta


@lru_cache(maxsize=8)
def theta_table(eta: float, n_grid: int = 40):
    """N grid and the step length theta (in stoichiometric times) that captures eta on average."""
    N_min = -np.log(1.0 - eta) * 1.02                       # below this even a vanishing step captures less than eta
    Ns = np.geomspace(N_min, 300.0, n_grid)
    th = np.array([optimize.brentq(lambda t: mean_capture(N, t) - eta, 1e-4, 1.0 / eta + 0.5) for N in Ns])
    return Ns, th


@lru_cache(maxsize=64)
def theta_at(eta: float, N: float) -> float:
    """Step length theta (in stoichiometric times) of an N-transfer-unit bed that captures eta on average."""
    return float(optimize.brentq(lambda t: mean_capture(N, t) - eta, 1e-4, 1.0 / eta + 0.5))


def air_props(T, P):
    """Viscosity (Pa s, Sutherland) and CO2-air diffusivity (m2/s, T^1.75 / P scaling of 1.6e-5 at 298 K, 1 bar)."""
    T = np.asarray(T, float)
    mu = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
    D = 1.6e-5 * (T / 298.15) ** 1.75 * 1e5 / P
    return mu, D


def pore_diffusivity(p, sb, T, Dm):
    """Effective pore diffusivity D_e (m2/s): molecular and Knudsen diffusion in series, eps_p / tau_p, times the
    Arrhenius factor of a diffusion barrier of the sorbent (E_diff) and the Monte Carlo factor De_factor."""
    DK = p.d_pore / 3.0 * np.sqrt(8.0 * R_GAS * T / (np.pi * M_CO2))
    Dp = 1.0 / (1.0 / Dm + 1.0 / DK)
    barrier = np.minimum(np.exp(-sb.E_diff / 8.314e-3 * (1.0 / T - 1.0 / 298.15)), 1.0)
    return p.eps_macro * Dp / p.tau_pellet * barrier * p.De_factor


def geometry(p, sb) -> dict:
    """Contactor geometry: adsorbent density in the pellet / wall and per contactor volume, open fraction, diffusion
    length l (volume / external surface) and the pore-term factor (3 slab, 15 sphere, on l^2 and R_p^2)."""
    rho_pel = sb.rho * 1e3 * (1.0 - p.eps_macro)
    if p.contactor == "monolith":
        w1 = p.mono_pitch - p.mono_wall                       # channel width (m)
        eps = (w1 / p.mono_pitch) ** 2
        half = p.mono_wall / 2.0
        return dict(kind="monolith", rho_pel=rho_pel, rho_s=(1.0 - eps) * rho_pel, eps=eps, w1=w1,
                    a=4.0 * w1 / p.mono_pitch ** 2, l=half, pore=half ** 2 / 3.0)
    if p.contactor == "beads":
        Rp = p.d_pellet / 2.0
        return dict(kind="beads", rho_pel=rho_pel, rho_s=(1.0 - p.eps_bed) * rho_pel, eps=p.eps_bed, d=p.d_pellet,
                    l=Rp / 3.0, pore=Rp ** 2 / 15.0)
    raise ValueError(p.contactor)


def _velocity_ergun(Lu, mu, rho, p):
    """Superficial velocity u at which the Ergun pressure drop of a bed of length L = Lu u equals p.dP_contactor."""
    eps, d = p.eps_bed, p.d_pellet
    a = Lu * 150.0 * mu * (1 - eps) ** 2 / (eps ** 3 * d ** 2)        # dP = a u^2 + b u^3
    b = Lu * 1.75 * rho * (1 - eps) / (eps ** 3 * d)
    # start at the smaller of the viscous and the inertial limit (both lie above the root of the convex cubic, so
    # Newton descends monotonically), stop at machine precision (about 6 steps)
    u = np.minimum(np.sqrt(p.dP_contactor / np.maximum(a, 1e-30)), np.cbrt(p.dP_contactor / np.maximum(b, 1e-30)))
    for _ in range(30):
        f = a * u * u + b * u ** 3 - p.dP_contactor
        un = np.maximum(u - f / (2 * a * u + 3 * b * u * u), 1e-6)
        done = bool(np.all(np.abs(un - u) <= 4e-16 * un))
        u = un
        if done:
            break
    return u


def velocity(g, Lu, mu, rho, p):
    """Superficial (face) velocity for residence time Lu = L / u at the contactor pressure drop."""
    if g["kind"] == "monolith":                     # dP = 28.45 mu (u / eps) L / w1^2 with L = Lu u
        return np.sqrt(p.dP_contactor * g["eps"] * g["w1"] ** 2 / (28.45 * mu * Lu))
    return _velocity_ergun(Lu, mu, rho, p)


def film(g, u, L, mu, rho, Dm):
    """Film mass-transfer coefficient (m/s)."""
    Sc = mu / (rho * Dm)
    if g["kind"] == "monolith":                     # developing laminar flow in square channels
        Re = rho * (u / g["eps"]) * g["w1"] / mu
        Sh = 2.696 * (1.0 + 0.139 * g["w1"] / np.maximum(L, 1e-6) * Re * Sc) ** 0.81
        return Sh * Dm / g["w1"]
    Re = rho * u * g["d"] / mu                      # Wakao-Funazkri
    return (2.0 + 1.1 * Sc ** (1 / 3) * Re ** 0.6) * Dm / g["d"]


def _theta_of(Ns, th, N):
    """theta(N) by interpolation in log N; below the grid the shortest step (bed far from eta) is returned."""
    return np.interp(np.log(np.maximum(N, Ns[0])), np.log(Ns), th)


def ldf_cycle(sb, p, T, P, wcap, t_reg, ok=None, lam=None, feas=None):
    """Cycles per hour and loading factor (fraction of the equilibrium working capacity used) per hour.
    T, P: adsorption temperature (K), pressure (Pa); wcap: working capacity (kg CO2/kg); t_reg: heating + cooling time (s);
    ok: hours that count for the choice of the geometry (default: all with wcap < 0.5 kg/kg); lam: residence time
    L / u (s) of a geometry chosen before (the choice is skipped); feas(h, f): True where the cycle reaches the product
    purity at loading f (hours h x candidates), so that the geometry is chosen among those that deliver the product.
    Returns n (1/h), f (-), and diagnostics."""
    T = np.atleast_1d(np.asarray(T, float))
    P = np.broadcast_to(np.asarray(P, float), T.shape)
    wcap = np.broadcast_to(np.asarray(wcap, float), T.shape)
    t_reg = np.broadcast_to(np.asarray(t_reg, float), T.shape)
    ok = (wcap < 0.5) if ok is None else np.broadcast_to(np.asarray(ok, bool), T.shape)
    if not ok.any():
        ok = np.ones(T.shape, bool)
    g = geometry(p, sb)
    x = p.x_co2_ppm * 1e-6
    rho = P * M_AIR / (R_GAS * T)
    c = x * P / (R_GAS * T)                                             # mol/m3
    qw = np.maximum(wcap, 1e-9) / M_CO2                                 # mol/kg working capacity
    K = g["rho_pel"] * qw / c                                           # chord of the isotherm over the cycle
    mu, Dm = air_props(T, P)
    De = pore_diffusivity(p, sb, T, Dm)
    Ns, th = theta_table(round(p.eta_cap, 4))
    t_st1 = g["rho_s"] * qw / c                                         # stoichiometric time per unit L / u

    def evaluate(h, lams):
        """Hours h (index array) x candidate residence times lams."""
        u = velocity(g, lams[None, :], mu[h, None], rho[h, None], p)
        kf = film(g, u, lams[None, :] * u, mu[h, None], rho[h, None], Dm[h, None])
        k = 1.0 / ((p.eps_macro + K[h, None]) * (g["l"] / kf + g["pore"] / De[h, None]))
        if p.axial_disp and g["kind"] == "beads":                      # Ruthven (1984): resistances add
            v = u / g["eps"]
            DL = 0.7 * Dm[h, None] + 0.5 * v * g["d"]
            k = 1.0 / (1.0 / k + (p.eps_macro + K[h, None]) * (1.0 - g["eps"]) / g["eps"] * DL / v ** 2)
        N = k * t_st1[h, None] * lams[None, :]
        theta = _theta_of(Ns, th, N)
        t_ads = np.maximum(theta * t_st1[h, None] * lams[None, :], t_reg[h, None])
        t_cyc = np.maximum(t_ads + t_reg[h, None], 3600.0 / p.max_cycles_per_h)
        f = p.eta_cap * theta
        inv = np.where(N >= Ns[0], t_cyc / (f * wcap[h, None]), np.inf)   # kg sorbent per kg/s CO2; inf: N too low
        return dict(u=u, kf=kf, k=k, N=N, theta=theta, t_ads=t_ads, t_cyc=t_cyc, f=f, inv=inv)

    if lam is None:
        # candidate residence times L / u from the transfer-unit grid at the median hour (film at its fast limit),
        # evaluated on a sample of the counted hours (every 4th, plus the hours of the longest stoichiometric time
        # and of the longest regeneration)
        k0 = 1.0 / ((p.eps_macro + K) * (g["pore"] / De))
        G0 = float(np.median((k0 * t_st1)[ok]))
        if p.ldf_N is None:
            lams = np.geomspace(Ns[0] / G0, 8.0 * Ns[-1] / G0, 2 * len(Ns))
        else:
            n_fix = max(float(p.ldf_N), Ns[0])
            lams = np.geomspace(n_fix / G0, 6.0 * n_fix / G0, 25)
        hk = np.flatnonzero(ok)
        h = np.unique(np.concatenate([hk[::4], hk[[np.argmax(t_st1[hk]), np.argmax(t_reg[hk])]]]))
        e = evaluate(h, lams)
        if feas is not None:
            e["inv"] = np.where(feas(h, np.minimum(e["f"], 1.0)), e["inv"], np.inf)
        if p.ldf_N is None:
            score = np.max(e["inv"], axis=0)
            if not np.isfinite(score).any():                            # some hours cannot reach eta at any L / u
                bad = np.sum(~np.isfinite(e["inv"]), axis=0)
                score = np.where(bad == bad.min(), np.max(np.where(np.isfinite(e["inv"]), e["inv"], 0.0), axis=0),
                                 np.inf)
            j = int(np.argmin(score))
        else:                                                           # fixed N at the median hour
            j = int(np.argmin(np.abs(np.median(e["N"], axis=0) - max(float(p.ldf_N), Ns[0]))))
        lam = float(lams[j])
    e = {k: v[:, 0] for k, v in evaluate(np.arange(len(T)), np.array([lam])).items()}
    fj = np.where(e["N"] >= Ns[0], np.minimum(e["f"], 1.0), 0.0)        # hours that cannot capture eta: no product
    return dict(n=3600.0 / e["t_cyc"], f=fj, k_ldf=e["k"], K=K, N=e["N"], theta=e["theta"], u=e["u"], L=lam * e["u"],
                lam=lam, t_ads=e["t_ads"], kf=e["kf"], De=De, rho_s=g["rho_s"],
                k_gas=1.0 / (1.0 / e["kf"] + g["pore"] / (g["l"] * De)))


def dT_rise(p, sb):
    """Temperature rise of the bed during adsorption (K): the heat of adsorption is carried out by the air."""
    x_mass = p.x_co2_ppm * 1e-6 * 44.01 / 28.96
    return p.eta_cap * x_mass * sb.hoa * 1e3 / 44.01 / 1.006
