"""Product purity and CO2 recovery from an equilibrium 5-step TVSA cycle with IAST (step 4).

Follows the PrISMa process layer (Charalambous et al., Nature 2024, SI section 3.2.1; Santori et al.),
per kg sorbent, dry CO2/N2 feed (O2 and Ar are lumped with N2):
  1 AS   adsorption at T_ads and the feed pressure P; bed and pellet voids hold feed gas.
  2 VS   vacuum at T_ads: the gas phase is removed down to P_vac with the adsorbed phase frozen,
         then the bed re-equilibrates; repeated on a falling pressure ladder -> waste (N2-rich).
  3 IHS  intermediate heating to T_med under P_vac, vented -> waste (desorbs the weak N2 first).
  4 HS   heating to T_des under P_vac -> CO2 product.
  5 CS   repressurisation and cooling with feed (closes the cycle; no gas leaves).
Mixture equilibrium: IAST with the multi-site Langmuir CO2 isotherm and a one-site Langmuir N2
isotherm (Henry constant = K_H,CO2 / S_N2 at 298 K, heat Q_N2, saturation n2_qs).

Outputs per T_ads (all per kg sorbent and cycle):
  product CO2 and N2, CO2 vented, purity, recovery = product / captured, and the isothermal work
  to pump the vented gas from its pressure to the ambient pressure.
The plant model interpolates these on a T_ads grid (tvsa.table), computed once per sorbent and site.
"""
from __future__ import annotations

from functools import lru_cache

from pathlib import Path

import numpy as np

from . import sorbents

R = 8.314                      # J/mol/K
RK = 8.314e-3                  # kJ/mol/K
T_PUMP = 300.0                 # K, gas temperature at the vacuum pump inlet (after recuperation)
N_VS = 24                      # pressure ladder of the vacuum step
N_IHS = 6
N_HS = 8
T_GRID = np.arange(170.0, 330.1, 4.0)
T_MED_OFFSETS = (0.0, 10.0, 25.0, 45.0)   # K above T_ads; 0 = no intermediate heating


# ------------------------------------------------------------------ pure isotherms
def co2_sites(sb):
    return [(qs, a, E) for qs, a, E in sb.sites]


def n2_sites(sb):
    KH298 = sum(qs * np.exp(a + E / (RK * 298.15)) for qs, a, E in sb.sites)      # mol/kg/bar
    qs = sb.n2_qs or sorbents.N2_QS_DEFAULT
    b298 = KH298 / sb.S_N2_298 / qs
    return [(qs, float(np.log(b298) - sb.Q_N2 / (RK * 298.15)), sb.Q_N2)]


def _b(sites, T):
    return [(qs, np.exp(a + E / (RK * T))) for qs, a, E in sites]


def q_pure(bs, p):
    return sum(qs * b * p / (1.0 + b * p) for qs, b in bs)


def pi_pure(bs, p):
    return sum(qs * np.log1p(b * p) for qs, b in bs)


def p_inv(bs, pi, p0=None):
    """Pressure whose reduced spreading pressure equals pi (Newton in ln p)."""
    Q = sum(qs for qs, _ in bs)
    KH = sum(qs * b for qs, b in bs)
    p = np.expm1(np.minimum(pi / Q, 50.0)) / (KH / Q) if p0 is None else p0
    p = np.maximum(p, 1e-30)
    for _ in range(30):
        f = pi_pure(bs, p) - pi
        du = np.clip(-f / np.maximum(q_pure(bs, p), 1e-300), -3.0, 3.0)
        p = p * np.exp(du)
        if np.all(np.abs(du) < 1e-10):
            break
    return p


def iast2(bs1, bs2, p1, p2):
    """Binary IAST: loadings [mol/kg] at partial pressures p1, p2 [bar]."""
    p1 = np.maximum(p1, 1e-30)
    p2 = np.maximum(p2, 1e-30)
    pi = np.maximum(pi_pure(bs1, p1), pi_pure(bs2, p2))        # lower bound: g(pi) >= 0
    P1 = P2 = None
    for _ in range(40):
        P1 = p_inv(bs1, pi, P1)
        P2 = p_inv(bs2, pi, P2)
        x1, x2 = p1 / P1, p2 / P2
        g = x1 + x2 - 1.0
        gp = -(x1 / q_pure(bs1, P1) + x2 / q_pure(bs2, P2))
        step = -g / gp
        pi = np.maximum(pi + step, 1e-300)
        if np.all(np.abs(g) < 1e-10):
            break
    x1, x2 = p1 / P1, p2 / P2
    s = x1 + x2
    x1, x2 = x1 / s, x2 / s
    qt = 1.0 / (x1 / q_pure(bs1, P1) + x2 / q_pure(bs2, P2))
    return x1 * qt, x2 * qt


# ------------------------------------------------------------------ bed equilibrium
def flash(bs1, bs2, c, N1, N2, p1, p2):
    """Partial pressures [bar] so that adsorbed + gas = N_i (mol/kg); c = gas mol/kg per bar."""
    u = np.log(np.maximum(np.stack([p1, p2]), 1e-30))
    N = np.stack([N1, N2])
    for _ in range(40):
        p = np.exp(u)
        q = np.stack(iast2(bs1, bs2, p[0], p[1]))
        F = q + c * p - N
        h = 1e-6
        J = np.empty((2, 2) + u.shape[1:])
        for j in range(2):
            uj = u.copy()
            uj[j] += h
            pj = np.exp(uj)
            qj = np.stack(iast2(bs1, bs2, pj[0], pj[1]))
            J[:, j] = ((qj + c * pj - N) - F) / h
        det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        d0 = -(J[1, 1] * F[0] - J[0, 1] * F[1]) / det
        d1 = -(-J[1, 0] * F[0] + J[0, 0] * F[1]) / det
        du = np.clip(np.stack([d0, d1]), -2.0, 2.0)
        du = np.where(np.isfinite(du), du, 0.0)
        u = u + du
        if np.all(np.abs(du) < 1e-9):
            break
    p = np.exp(u)
    q = iast2(bs1, bs2, p[0], p[1])
    return p[0], p[1], q[0], q[1]


def release(bs1, bs2, c, N1, N2, P, p1=None, p2=None):
    """Open-end desorption at total pressure P (one implicit batch-distillation step): the bed
    releases n mol/kg of gas with the composition of its own gas phase until the pressure is P.
    Returns (removed CO2, removed N2, p1, p2). If the bed is already below P nothing leaves.
    At P the gas composition y follows from (N1 - q1) (1 - y) = (N2 - q2) y with the IAST loadings q(yP, (1-y)P),
    a function that falls monotonically with y; it is solved by the Illinois method on logit(y) inside a bracket, so
    it always converges. p1, p2 (previous partial pressures) are not needed and kept for the call signature."""
    N1 = np.maximum(np.asarray(N1, float), 0.0)
    N2 = np.maximum(np.asarray(N2, float), 0.0)

    def g(z):
        y = 1.0 / (1.0 + np.exp(-z))
        q1, q2 = iast2(bs1, bs2, y * P, (1.0 - y) * P)
        return (N1 - q1) * (1.0 - y) - (N2 - q2) * y, q1, q2

    a = np.full(N1.shape, -40.0)
    b = np.full(N1.shape, 40.0)
    fa, _, _ = g(a)
    fb, _, _ = g(b)
    # no sign change in the bracket: g > 0 throughout means the bed holds (almost) no N2 above its loading, the gas is
    # CO2 (y -> 1); g < 0 throughout, the gas is N2 (y -> 0)
    pos, neg = (fa > 0) & (fb > 0), (fa < 0) & (fb < 0)
    for _ in range(80):
        cz = np.where(fa != fb, b - fb * (b - a) / np.where(fa != fb, fb - fa, 1.0), 0.5 * (a + b))
        cz = np.clip(cz, np.minimum(a, b), np.maximum(a, b))
        fc, _, _ = g(cz)
        same = fc * fb > 0                                     # root between a and c: keep a, halve fa (Illinois)
        a, fa = np.where(same, a, b), np.where(same, fa * 0.5, fb)
        b, fb = cz, fc
        if np.all((np.abs(b - a) < 1e-9) | (fc == 0)):
            break
    b = np.where(pos, 40.0, np.where(neg, -40.0, b))
    y = 1.0 / (1.0 + np.exp(-b))
    _, q1, q2 = g(b)
    n = (N1 - q1) + (N2 - q2) - c * P                          # gas released to reach P
    below = n <= 0.0
    r1 = np.where(below, 0.0, np.minimum(n * y, N1))
    r2 = np.where(below, 0.0, np.minimum(n * (1.0 - y), N2))
    return r1, r2, y * P, (1.0 - y) * P


def void_volume(sb, p) -> float:
    """m3 of gas-filled void (channels or bed voids + pores) per kg sorbent: contactor geometry of kinetics.py
    (monolith or beads); without kinetics the PrISMa bed (eps_bed 0.37, eps_pellet 0.35)."""
    if p.kinetics == "ldf":
        from . import kinetics
        g = kinetics.geometry(p, sb)
        return (g["eps"] + (1 - g["eps"]) * p.eps_macro) / g["rho_s"]
    rho_bulk = sb.rho * 1e3 * (1 - p.eps_pellet) * (1 - p.eps_bed)
    return (p.eps_bed + (1 - p.eps_bed) * p.eps_pellet) / rho_bulk


def cycle(sb, T_ads, P_feed, y_co2, T_med_off, T_des, P_vac, V, eta_vac, P_amb=1.01325, P_vs=None, load=1.0, res=None):
    """Run the 5-step cycle for arrays of T_ads (and T_med offsets). Returns a dict of arrays.
    load < 1: mass-transfer-limited adsorption step (kinetics.py) that ends with the CO2 loading at the residual loading
    of the cycle plus load x (equilibrium - residual); N2 is weakly adsorbed and fast and stays at its equilibrium
    loading, so the N2 per CO2 in the product rises."""
    T_ads = np.asarray(T_ads, float)
    if load < 1.0 and res is None:                              # CO2 left in the bed at the end of desorption
        full = cycle(sb, T_ads, P_feed, y_co2, T_med_off, T_des, P_vac, V, eta_vac, P_amb, P_vs)
        res = full["ads_co2"] - full["captured"]
    elif load >= 1.0:
        res = None
    P_vs = P_vac if P_vs is None else P_vs
    c1, c2 = co2_sites(sb), n2_sites(sb)
    cf = lambda T: 1e5 * V / (R * T)                           # mol/kg per bar
    # 1 adsorption
    T = T_ads
    p1 = np.full_like(T, y_co2 * P_feed)
    p2 = np.full_like(T, (1 - y_co2) * P_feed)
    q1, q2 = iast2(_b(c1, T), _b(c2, T), p1, p2)
    N1 = q1 + cf(T) * p1
    N2 = q2 + cf(T) * p2
    if res is not None:
        N1 = res + load * (N1 - res)
    N1_ads = N1.copy()
    vent1 = np.zeros_like(T)
    vent2 = np.zeros_like(T)
    work = np.zeros_like(T)                                    # kJ/kg sorbent

    def out(T, P, p1, p2, vent):
        """Release gas at total pressure P; vented gas is pumped to ambient (work), product is not
        (product pumping is counted in plant.py)."""
        nonlocal N1, N2, work
        r1, r2, p1, p2 = release(_b(c1, T), _b(c2, T), cf(T), N1, N2, P, p1, p2)
        N1, N2 = N1 - r1, N2 - r2
        if vent:
            work = work + (r1 + r2) * R * T_PUMP * np.log(P_amb / P) / eta_vac / 1e3
        return r1, r2, p1, p2

    # 2 vacuum step at T_ads down to P_vs (falling pressure ladder) -> waste
    for P in np.geomspace(P_feed, P_vs, N_VS + 1)[1:]:
        r1, r2, p1, p2 = out(T, P, p1, p2, True)
        vent1, vent2 = vent1 + r1, vent2 + r2
    # 3 intermediate heating to T_med under P_vac (vented), 4 heating to T_des under P_vac (product)
    prod1 = np.zeros_like(T)
    prod2 = np.zeros_like(T)
    T_med = np.minimum(T_ads + T_med_off, T_des)
    for n, T_from, T_to, to_product in ((N_IHS, T_ads, T_med, False),
                                        (N_HS, T_med, np.full_like(T, T_des), True)):
        for f in np.linspace(0, 1, n + 1)[1:]:
            T = T_from + f * (T_to - T_from)
            r1, r2, p1, p2 = out(T, P_vac, p1, p2, not to_product)
            if to_product:
                prod1, prod2 = prod1 + r1, prod2 + r2
            else:
                vent1, vent2 = vent1 + r1, vent2 + r2
    captured = prod1 + vent1
    purity = prod1 / np.maximum(prod1 + prod2, 1e-30)
    return dict(prod_co2=prod1, prod_n2=prod2, vent_co2=vent1, vent_n2=vent2, captured=captured,
                ads_co2=N1_ads, purity=purity, recovery=prod1 / np.maximum(captured, 1e-30), work=work)


LOADS = (0.03, 0.06, 0.1, 0.2, 0.4, 1.0)   # loadings of mass-transfer-limited steps with a full cycle table
VERSION = 4                         # cycle solver version (part of the cache key)
CACHE = Path(__file__).resolve().parent.parent / "results_dac" / "tvsa_cache"   # tables shared between processes


def _table_raw(sb, P_feed, y_co2, V, eta_vac, load):
    T = np.repeat(T_GRID, len(T_MED_OFFSETS))
    off = np.tile(np.array(T_MED_OFFSETS), len(T_GRID))
    res = None
    if load < 1.0:                                              # residual loading from the full-loading table
        t1 = table(sb, P_feed, y_co2, V, eta_vac, 1.0)
        res = (t1["ads_co2"] - t1["captured"]).ravel()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = cycle(sb, T, P_feed, y_co2, off, sb.T_des, sb.p_des, V, eta_vac, load=load, res=res)
    shape = (len(T_GRID), len(T_MED_OFFSETS))
    return {k: np.nan_to_num(r[k].reshape(shape)) for k in ("prod_co2", "prod_n2", "vent_co2", "vent_n2", "work",
                                                             "ads_co2", "captured")}


@lru_cache(maxsize=512)
def table(sb, P_feed: float, y_co2: float, V: float, eta_vac: float, load: float = 1.0):
    """Cycle results on T_GRID x T_MED_OFFSETS (2-D arrays) for a bed loaded to `load` of its working capacity.
    Cached per sorbent, site pressure and loading (in memory and, if CACHE is set, on disk)."""
    path = None
    if CACHE is not None:
        import hashlib
        import pickle
        CACHE.mkdir(parents=True, exist_ok=True)
        key = repr((VERSION, sb.name, sb.sites, sb.hoa, sb.T_des, sb.p_des, sb.S_N2_298, sb.Q_N2, sb.n2_qs, P_feed, y_co2, V,
                    eta_vac, load, tuple(T_GRID), T_MED_OFFSETS, N_VS, N_IHS, N_HS))
        path = CACHE / (hashlib.sha1(key.encode()).hexdigest() + ".pkl")
        if path.exists():
            try:
                return pickle.loads(path.read_bytes())
            except Exception:
                pass
    t = _table_raw(sb, P_feed, y_co2, V, eta_vac, load)
    if path is not None:
        import os
        import pickle
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps(t))
        try:
            tmp.replace(path)
        except OSError:
            tmp.unlink(missing_ok=True)
    return t


def at(sb, T_ads, P_feed, y_co2, V, eta_vac, purity_min, load=None):
    """Cycle results at hourly T_ads (linear in T) and hourly loading (load = None: full working capacity; otherwise
    linear in the loading between the LOADS tables). For each hour the T_med offset is chosen: the largest CO2 product
    among the offsets that reach purity_min (otherwise the purest); 'ok' is False if the purity is not reached.
    A partly loaded bed (mass-transfer-limited step, kinetics.py) holds less CO2 but its N2 stays at equilibrium, so
    less N2 leaves in the vacuum step and the purity falls."""
    args = (sb, round(float(P_feed), 2), float(y_co2), round(float(V), 7), float(eta_vac))
    x = np.clip(np.atleast_1d(np.asarray(T_ads, float)), T_GRID[0], T_GRID[-1])
    i = np.clip(np.searchsorted(T_GRID, x), 1, len(T_GRID) - 1)
    w = ((x - T_GRID[i - 1]) / (T_GRID[i] - T_GRID[i - 1]))[:, None]
    keys = ("prod_co2", "prod_n2", "vent_co2", "vent_n2", "work", "ads_co2", "captured")

    def col(t):
        return {k: (1 - w) * t[k][i - 1] + w * t[k][i] for k in keys}        # (H, offsets)

    full = col(table(*args, 1.0))
    if load is None:
        v = full
    else:
        lg = np.array(LOADS)
        f = np.clip(np.broadcast_to(np.asarray(load, float), x.shape), lg[0], 1.0)
        j = np.clip(np.searchsorted(lg, f), 1, len(lg) - 1)
        v = {k: np.zeros((len(x), len(T_MED_OFFSETS))) for k in keys}
        for jj in np.unique(j):
            m = j == jj
            lo, hi = col(table(*args, float(lg[jj - 1]))), col(table(*args, float(lg[jj])))
            a = ((f[m] - lg[jj - 1]) / (lg[jj] - lg[jj - 1]))[:, None]
            for k in keys:
                v[k][m] = (1 - a) * lo[k][m] + a * hi[k][m]
    p1, p2, v1 = v["prod_co2"], v["prod_n2"], v["vent_co2"]
    pur = p1 / np.maximum(p1 + p2, 1e-30)
    ok = pur >= purity_min
    k = np.argmax(np.where(ok, p1, -1.0 + pur), axis=1)
    r = np.arange(len(x))
    # cyclic steady state: CO2 taken up from the feed (loading at the end of adsorption minus the residual loading of
    # the full cycle) against CO2 released (product + vented); 1 = closed balance
    res_full = full["ads_co2"] - full["captured"]
    closure = (v["ads_co2"] - res_full) / np.maximum(v["captured"], 1e-30)
    out = dict(prod_co2=p1[r, k], purity=pur[r, k], recovery=p1[r, k] / np.maximum(p1[r, k] + v1[r, k], 1e-30),
               work=v["work"][r, k], ok=ok[r, k], T_med_off=np.array(T_MED_OFFSETS)[k],
               vent_co2=v1[r, k], prod_n2=p2[r, k], vent_n2=v["vent_n2"][r, k], closure=closure[r, k])
    if load is not None:
        out["ok"] = out["ok"] & (np.broadcast_to(np.asarray(load, float), x.shape) > 0)
    return out


@lru_cache(maxsize=256)
def _purity_max(sb, P_feed: float, y_co2: float, V: float, eta_vac: float) -> np.ndarray:
    """Highest product purity over the T_med offsets on the T_GRID x LOADS grid."""
    out = np.empty((len(T_GRID), len(LOADS)))
    for j, ld in enumerate(LOADS):
        t = table(sb, P_feed, y_co2, V, eta_vac, float(ld))
        out[:, j] = np.max(t["prod_co2"] / np.maximum(t["prod_co2"] + t["prod_n2"], 1e-30), axis=1)
    return out


def purity_ok(sb, T_ads, P_feed, y_co2, V, eta_vac, purity_min, load) -> np.ndarray:
    """Fast test whether the cycle can reach purity_min at T_ads and loading `load` (any shapes that broadcast):
    bilinear interpolation of the best purity over the offsets. For choosing the contactor geometry; the hourly
    results use at()."""
    tab = _purity_max(sb, round(float(P_feed), 2), float(y_co2), round(float(V), 7), float(eta_vac))
    x = np.clip(np.asarray(T_ads, float), T_GRID[0], T_GRID[-1])
    f = np.asarray(load, float)
    x, f = np.broadcast_arrays(x, f)
    lg = np.array(LOADS)
    i = np.clip(np.searchsorted(T_GRID, x), 1, len(T_GRID) - 1)
    j = np.clip(np.searchsorted(lg, np.clip(f, lg[0], 1.0)), 1, len(lg) - 1)
    a = (x - T_GRID[i - 1]) / (T_GRID[i] - T_GRID[i - 1])
    b = (np.clip(f, lg[0], 1.0) - lg[j - 1]) / (lg[j] - lg[j - 1])
    pur = ((1 - a) * (1 - b) * tab[i - 1, j - 1] + a * (1 - b) * tab[i, j - 1]
           + (1 - a) * b * tab[i - 1, j] + a * b * tab[i, j])
    return (pur >= purity_min) & (f > 0)
