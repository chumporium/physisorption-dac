"""Desorption at 100 or 150 C and prescreen temperature for the real MOFs.

The main screen prescreens the real MOFs at 225 K with vacuum desorption at 100 C. Here they get a 150 C option (the
plant picks 100 or 150 C,
with the desorption pressure, per case; the 230 C oil loop covers 150 C + 20 K). Candidates:
  stage2 : the real MOFs of the stored stage-2 screen (best of each cold source, current prescreen)
  x150   : MOFs that pass the prescreen only with 150 C desorption (225 K)
  x195   : MOFs that pass only at 195 K (reachable with LNG cold), with 100 or 150 C desorption
Each MOF is evaluated at the five stage-1 climate sites with the architectures that win with and without LNG (x195:
LNG only), with the 100 / 150 C choice (variant t150) and, for the stage-2 MOFs, with desorption at 100 C only (t100).
python -m dacsys.sensitivity.mof_regeneration [--workers N] [--limit K] -> results_dac/study5/mof_regeneration.csv"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from .. import results as R

SITES = ("Singapore", "Riyadh", "London", "Kiruna", "Tibet")          # one per main Koppen group (stage 1)
ARCH = (("cond_silica", "ambient"), ("freeze", "vcr"), ("cond_silica", "vcr"), ("freeze", "gax"),
        ("freeze", "lng"), ("cond", "lng"))
VARIANTS = {"t100": (373.15,), "t150": (373.15, 423.15)}
P_CO2 = 4.2e-4


def _passes(s, T_cold, T_des, min_mmolg=0.1):
    return float(s.q(T_cold, P_CO2) - s.q(T_des, 0.01)) >= min_mmolg


def candidates():
    """(sorbent, group) of the three candidate groups."""
    from .. import prisma, sorbents
    names = prisma.register()
    fits = prisma.load_fits()
    good = [n for n in names if prisma.fit_ok(n, fits)]
    cur = {n for n in good if _passes(sorbents.get(n), 225.0, 373.15)}
    p150 = {n for n in good if _passes(sorbents.get(n), 225.0, 423.15)} - cur
    p195 = {n for n in good if _passes(sorbents.get(n), 195.0, 373.15) or _passes(sorbents.get(n), 195.0, 423.15)}
    p195 -= cur | p150
    d, _ = R.load()
    st2 = sorted(set(R.db(d).sorbent))
    return [(n, "stage2") for n in st2] + [(n, "x150") for n in sorted(p150)] + [(n, "x195") for n in sorted(p195)]


_CACHE: dict = {}


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma
    from ..levers import Case, Prm, with_
    site, sorb, group = args
    if not _CACHE:
        prisma.register()
    if site not in _CACHE:
        w = cs.load(site)
        res = plant.resources(w, Prm())
        _CACHE[site] = (w, res, plant.amine(w, res, Prm())["amine_lcoc_base"])
    w, res, amine = _CACHE[site]
    rows = []
    for d, c in ARCH:
        if group == "x195" and c != "lng":                    # pass only at 195 K: reachable with LNG cold only
            continue
        for vname, Ts in VARIANTS.items():
            if group != "stage2" and vname == "t100":          # new candidates: the 100 / 150 C choice includes 100 C
                continue
            case = with_(Case(site=site), sorbent=sorb, drying=d, cold=c, T_des_opt=Ts)
            if not case.applicable:
                continue
            r = plant.evaluate(case, w, res)
            rows.append(dict(site=site, sorbent=sorb, group=group, drying=d, cold=c, variant=vname,
                             status=r["status"], lcoc=r.get("lcoc"), amine=amine, T_design=r.get("T_design"),
                             T_des=r.get("T_des"), p_des=r.get("p_des"), wcap_mmolg=r.get("wcap_mmolg")))
    return rows


def summary(df):
    df = df[df.status == "ok"].copy()
    df["ratio"] = df.lcoc / df.amine
    df["lng"] = df.cold == "lng"
    pd.set_option("display.width", 250)
    b = df.groupby(["site", "lng", "variant"]).ratio.min().unstack("variant")
    print("best ratio per site, without / with LNG:\n", b.round(2).to_string())
    g = df.groupby(["site", "lng", "variant", "group"]).ratio.min().unstack(["variant", "group"])
    print("best ratio per candidate group:\n", g.round(2).to_string())
    t = df[df.variant == "t150"]
    best = t.loc[t.groupby(["site", "lng", "sorbent"]).ratio.idxmin()]
    print("share of MOFs (best architecture) choosing 150 C:\n",
          best.groupby(["lng", "group"]).T_des.apply(lambda x: (x > 400).mean()).round(2).to_string())
    k = df.pivot_table(index=["site", "sorbent", "drying", "cold"], columns="variant", values="ratio")
    k["gain"] = 1 - k.t150 / k.t100
    print("relative gain from the 150 C option (all ok cases): median %.3f, 90th pct %.3f, max %.3f"
          % (k.gain.median(), k.gain.quantile(0.9), k.gain.max()))
    top = best.sort_values("ratio").groupby(["site", "lng"]).head(3)[["site", "lng", "sorbent", "group", "drying",
                                                                     "cold", "T_des", "p_des", "ratio"]]
    print("three best MOFs per site with the 150 C option:\n", top.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="test: first K MOFs of each group, one site")
    ap.add_argument("--summary", action="store_true", help="only summarise the stored csv")
    a = ap.parse_args()
    out = R.RES / ("mof_regeneration_test.csv" if a.limit else "mof_regeneration.csv")
    if a.summary:
        summary(pd.read_csv(out))
        raise SystemExit
    cand = candidates()
    print({g: sum(1 for _, x in cand if x == g) for g in ("stage2", "x150", "x195")}, flush=True)
    sites = SITES
    if a.limit:
        cand = [c for g in ("stage2", "x150", "x195") for c in [x for x in cand if x[1] == g][:a.limit]]
        sites = SITES[2:3]
    part = out.with_suffix(".jsonl")
    done = set()
    if part.exists() and not a.limit:
        for l in part.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done.add((r["site"], r["sorbent"]))
    elif part.exists():
        part.unlink()
    jobs = [(s, n, g) for n, g in cand for s in sites if (s, n) not in done]
    print(f"{len(jobs)} jobs ({len(done)} done)", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, part.open("a") as fh:
        futs = [ex.submit(_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            for r in f.result():
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    rows = [json.loads(l) for l in part.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    summary(df)
