"""Monte Carlo of the adsorbent that reaches parity: hydrophobic, K_H = 0.1 mol/kg/Pa,
Q_st = 55 kJ/mol, with 2 mm beads (base contactor) and 0.5 mm beads, and the reference adsorbent with 0.5 mm beads.
Same samples as the main Monte Carlo analysis (mc5.sample, seed 42, independent case); the architecture of each case is
that of vacuum_pump_cost.configs (as in contactor_kinetics), operating variables re-optimised per sample. Each sample is
compared with the
base amine benchmark and with the long-term energy demand (no explicit sorbent; see amine_variants).
python -m dacsys.sensitivity.mc_fast_contactor [--n 200] [--sites all] [--workers N] ->
results_dac/study5/mc_fast_contactor.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .. import mc5
from .. import results as R
from .vacuum_pump_cost import configs

FAST = dict(contactor="beads", d_pellet=0.5e-3)
CASES = {"KH0.1_Q55_2mm": ("KH0.1_Q55", {}), "KH0.1_Q55_05mm": ("KH0.1_Q55", FAST), "reference_05mm": ("reference", FAST)}
OUT = R.RES / "mc_fast_contactor.csv"


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma, sorbents, study5
    from ..levers import Case, with_
    study5.register()
    prisma.register()
    sorbents.register(sorbents.parametric("PO:Q55_KH0.1", 0.1, 55.0, 4.0, S_N2_298=20000.0, cost=10.0, water="phob"))
    site, cfg, samples = args
    w = cs.load(site)
    rows = []
    for i, s in samples.iterrows():
        kw = mc5._prm_kw(s)
        p = with_(Case(site=site), **kw).prm
        res = plant.resources(w, p)
        am = plant.amine(w, res, p)["amine_lcoc_base"]
        am_lt = plant.amine(w, res, with_(Case(site=site), amine_present=False, amine_sorbent=0.0, **kw).prm)[
            "amine_lcoc_base"]
        for name, (base, extra) in CASES.items():
            if base not in cfg:
                continue
            sorb, dry, cold, ex0 = cfg[base]
            case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **ex0, **extra, **kw)
            r = plant.evaluate(case, w, res)
            rows.append(dict(site=site, sample=i, config=name, status=r["status"], lcoc=r.get("lcoc", np.inf),
                             amine=am, amine_longterm=am_lt))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sites", default="Madrid")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=5)
    a = ap.parse_args()
    cf = configs()
    sites = R.ORDER if a.sites == "all" else a.sites.split(",")
    samples = mc5.sample(np.random.default_rng(42), 200)      # identical to the main analysis
    samples = samples.iloc[:a.n]
    out = OUT if a.sites == "all" else OUT.with_name("mc_fast_contactor_test.csv")
    done = set()
    if out.exists():
        old = pd.read_csv(out, usecols=["site", "sample"])
        done = set(zip(old.site, old["sample"]))
    jobs = []
    for site in sites:
        smp = samples[[(site, i) not in done for i in samples.index]]
        for k in range(0, len(smp), a.chunk):
            jobs.append((site, cf[site], smp.iloc[k:k + a.chunk]))
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            pd.DataFrame(f.result()).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(k, "/", len(futs), flush=True)
    df = pd.read_csv(out)
    for col in ("amine", "amine_longterm"):
        df["r"] = df.lcoc / df[col]
        g = df.groupby(["config", "site"]).r.agg(median="median", p_win=lambda x: (x < 1).mean())
        print(col)
        print(g.groupby("config").agg(med_lo=("median", "min"), med_hi=("median", "max"), med=("median", "median"),
                                      pwin_lo=("p_win", "min"), pwin_hi=("p_win", "max")).round(3))
