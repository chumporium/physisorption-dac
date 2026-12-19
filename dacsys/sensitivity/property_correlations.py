"""Correlations between the target properties over the PrISMa MOFs, and how many MOFs meet pairs of targets.

Properties per MOF (PrISMa simulated set): CO2 Henry constant at 298 K (mol/kg/Pa), average CO2 heat of adsorption
(kJ/mol), CO2/N2 Henry selectivity, water Henry constant (mol/kg/Pa) and water-resistant capacity WRC (wet / dry CO2
uptake, NGCC case). Output: results_dac/study5/property_correlations.csv (Spearman), property_counts.csv (MOFs meeting
targets).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import prisma

OUT = Path(__file__).resolve().parents[2] / "results_dac" / "study5"


def table() -> pd.DataFrame:
    fits = prisma.load_fits()
    names = prisma.register(experimental=False)
    pre = {n[3:] for n in prisma.prescreen(names)}
    rows = []
    for m, f in fits.items():
        qs, kh_w, dh_w, wrc = f["h2o"]
        rows.append(dict(mof=m, prescreen=m in pre, KH=f["KH_CO2"], Qst=f["hoa"], S=f["S_N2"], KH_w=kh_w, WRC=wrc))
    return pd.DataFrame(rows)


def main():
    d = table()
    cols = ["KH", "Qst", "S", "KH_w", "WRC"]
    out = []
    for sub, x in (("all", d), ("prescreen", d[d.prescreen])):
        c = x[cols].rank().corr()
        c["set"], c["n"] = sub, len(x)
        out.append(c)
    corr = pd.concat(out)
    corr.to_csv(OUT / "property_correlations.csv")
    cnt = []
    x = d[d.prescreen]
    for kh in (0.003, 0.01, 0.03, 0.1):
        for q in (40, 50, 55):
            for wrc in (0.0, 0.8):
                for s in (0, 2000, 20000):
                    ok = (x.KH >= kh) & (x.Qst >= q) & (x.WRC >= wrc) & (x.S >= s)
                    cnt.append(dict(KH=kh, Qst=q, WRC=wrc, S=s, n=int(ok.sum())))
    cnt = pd.DataFrame(cnt)
    cnt.to_csv(OUT / "property_counts.csv", index=False)
    pd.set_option("display.width", 160)
    print(corr.round(2))
    print(cnt[(cnt.S.isin([0, 2000]))].pivot_table(index=["KH", "Qst"], columns=["WRC", "S"], values="n"))
    for kh in (0.01, 0.03, 0.1):
        y = x[x.KH >= kh]
        print(f"KH>={kh}: n={len(y)}, median Qst {y.Qst.median():.1f}, WRC>=0.8 share {np.mean(y.WRC >= 0.8):.2f}, "
              f"median log10 KH_w {np.log10(y.KH_w).median():.1f}")
    print("all prescreen: WRC>=0.8 share", round(float(np.mean(x.WRC >= 0.8)), 2), "max KH among WRC>=0.8:",
          x[x.WRC >= 0.8].KH.max(), "max Qst among WRC>=0.8:", x[x.WRC >= 0.8].Qst.max())


if __name__ == "__main__":
    main()
