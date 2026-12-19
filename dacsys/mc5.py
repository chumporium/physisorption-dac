"""Monte Carlo robustness of the physisorption-vs-amine boundary.

For every site, the architecture chosen in the base run is kept and the uncertain assumptions
are sampled jointly; operating variables (T_ads, recuperator, sizes) are re-optimised per sample.
Three physisorption configurations per site, each against the amine range of the same sample:
  13X_best   : 13X, best architecture without LNG
  13X_lng    : 13X with free LNG cold (Kim et al. reference)
  target     : reference adsorbent P_KH0.03_Q50_phob_S20000, best architecture without LNG
  prisma     : best real PrISMa MOF of the site, best architecture without LNG (stage 1 + 2)

python -m dacsys.mc5 --only prisma   adds one configuration to an existing run (resumable per config)

python -m dacsys.mc5 [--n 200] [--workers 26] -> results_dac/study5/mc.csv
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import climate_sites as cs
from .levers import Case, Prm, with_

OUT = Path(__file__).resolve().parent.parent / "results_dac" / "study5"
TARGET = "P_KH0.03_Q50_phob_S20000"
_P0 = Prm()


# uncertain assumptions: name -> (distribution, low, high)
SPECS = {
    "dP_contactor": ("lu", 100.0, 1000.0),
    "f_gax": ("u", 0.7, 1.4), "f_vcr": ("lu", 0.75, 2.5),               # heat pumps: 300-1000 EUR/kW (Marina et al.)
    "sorbent_cost_factor": ("lu", 0.5, 2.0),
    "c_ptc": ("u", 150.0, 350.0), "c_pv": ("u", 400.0, 900.0), "c_batt": ("u", 100.0, 250.0), "c_tank": ("u", 15.0, 40.0),
    "discount": ("u", 0.05, 0.10),
    "De_factor": ("lu", 0.5, 2.0),                                     # tortuosity 1.3-5.2 around 2.6 (Hu 2014; Azzan 2025; Kaerger 2012: 2-5)
    "gax_derate": ("u", 0.75, 0.95), "dT_freeze": ("u", 2.0, 5.0), "eta_cap": ("u", 0.7, 0.9),
    "amine_capex": ("u", 600.0, 1500.0),
    "amine_energy": ("u", 0.75, 1.25),                                 # ~6 GJ/t (McQueen) .. 9.3 GJ/t (Deutz & Bardow)
    "netl_ua_unit": ("lu", 8.6e5, 7.5e7),                              # heat-exchanger unit, NETL vendor range
    "f_aux": ("lu", 0.5, 2.0),                                         # fans, dry coolers, contactor, silica gel
    "f_vac": ("lu", 0.5, 2.0),                                         # vacuum-pump cost (NETL / Seider envelope)
    "f_hx": ("u", 0.75, 1.28),                                         # NETL heat-exchanger correlation, -25/+28 %
    "life_batt": ("u", 10.0, 20.0),                                    # Li-ion battery life around 15 years (NREL)
    "life_sorbent": ("u", 5.0, 25.0),                                  # PrISMa 5 y to no replacement (Kim 2025)
}
# correlated case: correlation of annual log-changes of US producer price indices 2005-2025 (FRED/BLS): between
# equipment classes (pumps and compressors WPU1141, heat exchangers PCU332410, metal tanks PCU332420, fans PCU333413)
# median 0.75 (0.58-0.86); heating equipment incl. solar collectors (PCU333414) vs metal tanks 0.61; PV module vs Li-ion
# cell prices (Our World in Data: IRENA/Nemet and Ziegler & Trancik) 0.09 (1992-2024) to 0.21 (2010-2024)
CORR_GROUPS = ((("f_hx", "f_aux", "f_vac", "f_gax", "f_vcr", "amine_capex"), 0.75),
               (("c_pv", "c_batt"), 0.2), (("c_ptc", "c_tank"), 0.6))


def corr_matrix(names=tuple(SPECS), rho_all=None):
    """Correlation matrix of CORR_GROUPS; rho_all replaces every group correlation (sensitivity to the assumed values)."""
    idx = {k: i for i, k in enumerate(names)}
    R = np.eye(len(names))
    for group, rho in CORR_GROUPS:
        rho = rho if rho_all is None else rho_all
        for a in group:
            for b in group:
                if a != b:
                    R[idx[a], idx[b]] = rho
    return R


def sample(rng, n, corr=False, rho_all=None):
    """Joint samples of the uncertain assumptions through a Gaussian copula: the same standard normals give the
    independent case (corr=False) and the correlated case of CORR_GROUPS (corr=True)."""
    from scipy.stats import norm
    names = list(SPECS)
    z = rng.standard_normal((n, len(names)))
    if corr:
        z = z @ np.linalg.cholesky(corr_matrix(names, rho_all)).T
    q = norm.cdf(z)
    out = {}
    for j, k in enumerate(names):
        dist, lo, hi = SPECS[k]
        out[k] = lo + (hi - lo) * q[:, j] if dist == "u" else np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * q[:, j])
    df = pd.DataFrame(out)
    # O&M share rises with the capital cost (degradation): through the low / base / high pairs of Prm.amine_capex and
    # Prm.amine_om
    df.insert(df.columns.get_loc("amine_capex") + 1, "amine_om",
              np.interp(df.amine_capex, _P0.amine_capex, _P0.amine_om))
    return df


def _prm_kw(s: pd.Series) -> dict:
    return dict(dP_contactor=s.dP_contactor, c_abs_rej=_P0.c_abs_rej * s.f_gax, c_hp_heat=_P0.c_hp_heat * s.f_vcr,
                sorbent_cost_factor=s.sorbent_cost_factor, c_ptc=s.c_ptc, c_pv=s.c_pv,
                c_batt=s.c_batt, c_tank=s.c_tank, discount=s.discount, De_factor=s.De_factor,
                gax_derate=s.gax_derate, dT_freeze=s.dT_freeze, eta_cap=s.eta_cap, life_sorbent=s.life_sorbent,
                amine_capex=(s.amine_capex,) * 3, amine_om=(s.amine_om,) * 3,
                amine_energy_factor=(s.amine_energy,) * 3, netl_ua_unit=s.netl_ua_unit, f_hx=s.f_hx,
                c_fan=_P0.c_fan * s.f_aux, vac_install=_P0.vac_install * s.f_vac, life_batt=s.life_batt,
                c_vac=_P0.c_vac * s.f_vac, c_rej=_P0.c_rej * s.f_aux,
                c_contactor=_P0.c_contactor * s.f_aux, c_silica_sys=_P0.c_silica_sys * s.f_aux)


def _job(site, configs, samples):
    from . import plant, prisma, study5
    study5.register()
    prisma.register()
    w = cs.load(site)
    rows = []
    for i, s in samples.iterrows():
        kw = _prm_kw(s)
        res = plant.resources(w, with_(Case(site=site), **kw).prm)
        am = plant.amine(w, res, with_(Case(site=site), **kw).prm)["amine_lcoc_base"]
        for name, (sorb, dry, cold) in configs.items():
            case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **kw)
            r = plant.evaluate(case, w, res)
            rows.append(dict(site=site, sample=i, config=name, lcoc=r.get("lcoc", np.inf), amine=am,
                             **parity(r, am, case.prm, cold == "lng")))
    return rows


def parity(r: dict, amine: float, p: Prm, lng: bool) -> dict:
    """Parity thresholds of one sample, first order (design kept): installed heat-exchanger cost per m2 of coil and
    price of the cold (USD/GJ) at which the LCOC equals the amine LCOC. With re-optimisation the LCOC rises less
    steeply with the heat-exchanger cost, so the heat-exchanger threshold is a lower bound."""
    if r.get("status") != "ok":
        return dict(hx_m2=np.nan, hx_par=np.nan, cold_GJ=np.nan, cold_par=np.nan)
    m2 = p.hx_cost_m2 * (p.f_cryo_installed if lng and p.hx_cost_model == "netl" and p.c_hx_area is None else 1.0)
    hx_t = r["capex_hx"] * (p.crf + p.om_proc) / max(r["co2_t_per_kgs"], 1e-9)     # USD/t from the exchangers
    gap = amine - r["lcoc"]
    return dict(hx_m2=m2, hx_par=m2 * (1.0 + gap / hx_t) if hx_t > 0 else np.nan, cold_GJ=r["cold_GJ"],
                cold_par=gap / r["cold_GJ"] if lng and r["cold_GJ"] > 0 else np.nan)


def run(n, workers, only=None, corr=False, rho_all=None):
    d = pd.read_csv(OUT / "cases.csv")
    ok = d[d.status == "ok"]
    m = ok[(ok.sorbent == "13X") & ok.lever.isin(["B0", "RQ1x2"])]
    t = ok[(ok.sorbent == TARGET) & ok.lever.isin(["RQ5", "RQ5free"]) & (ok.cold != "lng")]
    pr = ok[ok.lever.isin(["PR1", "PR2"])]
    prl = ok[ok.lever == "PRL"]                                    # stage-2 MOFs with LNG cold
    tag = ("_corr" if corr else "") + (f"_rho{rho_all:g}" if corr and rho_all is not None else "")
    samples = sample(np.random.default_rng(42), n, corr, rho_all)
    samples.to_csv(OUT / f"mc_samples{tag}.csv", index_label="sample")
    jobs = []
    for site in cs.SITES:
        cfg = {}
        for name, x in (("13X_best", m[(m.site == site) & (m.cold != "lng")]),
                        ("13X_lng", m[(m.site == site) & (m.cold == "lng")]),
                        ("target", t[t.site == site]),
                        ("prisma", pr[pr.site == site]),
                        ("prisma_lng", prl[prl.site == site])):
            if len(x) and (only is None or name in only):
                b = x.loc[x.lcoc.idxmin()]
                cfg[name] = (b.sorbent, b.drying, b.cold)
        for k in range(0, n, 10):
            jobs.append((site, cfg, samples.iloc[k:k + 10]))
    part = OUT / f"mc_part{tag}.csv"
    done = set()
    if part.exists():
        prev = pd.read_csv(part)
        done = set(zip(prev.site, prev["sample"], prev.config))
    jobs = [(st, {k: v for k, v in cfg.items() if not all((st, i, k) in done for i in smp.index)}, smp)
            for st, cfg, smp in jobs]
    jobs = [j for j in jobs if j[1]]
    print(f"{len(jobs)} jobs to run", flush=True)
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_job, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            pd.DataFrame(f.result()).to_csv(part, mode="a", header=not part.exists(), index=False)
            if i % 10 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} jobs", flush=True)
    rows = pd.read_csv(part).to_dict("records")
    df = pd.DataFrame(rows)
    df["ratio"] = df.lcoc / df.amine
    df.to_csv(OUT / f"mc{tag}.csv", index=False)
    summ = df.groupby(["site", "config"])["ratio"].agg(
        p10=lambda x: x.quantile(0.1), median="median", p90=lambda x: x.quantile(0.9),
        p_win=lambda x: (x < 1).mean()).reset_index()
    summ.to_csv(OUT / f"mc_summary{tag}.csv", index=False)
    print(summ.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--only", default=None, help="comma-separated configurations")
    ap.add_argument("--corr", action="store_true", help="correlated samples -> mc_corr.csv")
    ap.add_argument("--rho", type=float, default=None, help="with --corr: one correlation for all groups -> mc_corr_rho<x>.csv")
    a = ap.parse_args()
    run(a.n, a.workers, a.only.split(",") if a.only else None, a.corr, a.rho)
