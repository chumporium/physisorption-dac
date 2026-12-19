"""Extrapolation of the fitted CO2 isotherms to air (40 Pa CO2) and sub-ambient temperatures.

The multi-site Langmuir fits of the PrISMa isotherms (prisma.py) are fitted at flue-gas conditions; the plant uses them
at 40 Pa and 195-298 K. Two checks:
  1 simulation: the 54 MOFs that are also in the GCMC set of Kim et al. (EES 2025, Data S1, Fig. 2; DDEC charges) --
    uptake at 40 Pa, 298 and 220 K, and Henry constants at 298, 220 and 160 K. The 298 K deviation measures the
    difference between the two simulation sets; the change of the deviation from 298 K to 220 K (or 160 K) measures
    the extrapolation of the fit. Split by the number of sites of the fit (heterogeneous sites).
  2 experiment: CALF-20 (Kim et al., 40 Pa at 180-220 K and isotherms at 195-303 K) for the PrISMa fit and for the
    CALF-20 isotherm of the model; zeolite 13X at 195 K, 0.5-10 mbar (points not used in its fit); Mg-MOF-74 at
    400 ppm and 298 K (Queen et al. 2014 isotherm fit; TGA uptake of Choi et al. 2012). Mg-MOF-74 at sub-ambient
    temperatures: mgmof74_isotherm.py.
python -m dacsys.sensitivity.isotherm_validation -> results_dac/study5/isotherm_validation_gcmc.csv,
isotherm_validation_exp.csv"""
import numpy as np
import pandas as pd

from .. import prisma, sorbents, study5
from .. import results as R

DATA = R.ROOT / "data" / "kim2025" / "Data S1.xlsx"   # supplementary file of Kim et al. (2025), not included
P40 = 40e-5                                                      # bar


def henry(s, T):
    return float(s.q(T, 1e-9) / 1e-9 / 1e5)                      # mol/kg/Pa


def gcmc():
    fits = prisma.load_fits()
    k = pd.read_excel(DATA, sheet_name="Fig2", header=0)
    k = k.rename(columns={k.columns[0]: "name"})
    k["ref"] = k.name.str.replace("_DDEC", "", regex=False)
    by = {n.replace("_clean", ""): n for n in fits}
    rows = []
    for _, r in k[k.ref.isin(by)].iterrows():
        m = by[r.ref]
        s = sorbents.get(prisma.PREFIX + m)
        row = dict(mof=m, n_sites=len(fits[m]["sites"]), fit_ok=prisma.fit_ok(prisma.PREFIX + m, fits),
                   q298=float(s.q(298.0, P40)), q220=float(s.q(220.0, P40)),
                   q298_kim=r.iloc[8], q220_kim=r.iloc[9],
                   KH298=henry(s, 298.0), KH220=henry(s, 220.0), KH160=henry(s, 160.0),
                   KH298_kim=r.iloc[2], KH220_kim=r.iloc[3], KH160_kim=r.iloc[4])
        rows.append(row)
    d = pd.DataFrame(rows)
    for a in ("q298", "q220", "KH298", "KH220", "KH160"):
        d[f"lr_{a}"] = np.log10(d[a] / d[f"{a}_kim"])
    d["extrap_q220"] = d.lr_q220 - d.lr_q298                     # change of the deviation 298 -> 220 K
    d["extrap_KH220"] = d.lr_KH220 - d.lr_KH298
    d["extrap_KH160"] = d.lr_KH160 - d.lr_KH298
    return d


def experiment():
    study5.register()
    x = pd.ExcelFile(DATA)
    rows = []
    a = x.parse("Fig3a", header=None)
    blocks = {"13X": (4, 5), "CALF-20": (6, 7)}                  # the last block (180, 195, 220 K) is CALF-20 (Fig. 3a)
    for mat, (ct, cq) in blocks.items():
        for T, q in a.iloc[2:, [ct, cq]].dropna().astype(float).values:
            rows.append(dict(material=mat, T=T, p_bar=P40, q_exp=q, source="Kim 2025 Fig. 3a"))
    e = x.parse("Fig3d-e", header=None)
    for col, (mat, T) in {0: ("13X", 195.0), 6: ("CALF-20", 195.0), 8: ("CALF-20", 283.0), 10: ("CALF-20", 293.0),
                          12: ("CALF-20", 303.0)}.items():
        v = e.iloc[3:, [col, col + 1]].dropna().astype(float).values
        # below ~0.4 mbar at 195 K the first doses are taken up completely (uptake rises in equal steps at an
        # unresolved pressure), so only points from 0.5 mbar are equilibrium data
        for p, q in v[(v[:, 0] >= 5e-4) & (v[:, 0] <= 0.01)]:
            rows.append(dict(material=mat, T=T, p_bar=p, q_exp=q, source="Kim 2025 Fig. 3d-e"))
    # Mg-MOF-74 at 400 ppm, 25 C: volumetric isotherm fits (Queen 2014 at the measured 25 C; Mason 2011, 278-473 K)
    # and the TGA uptake of Choi et al. 2012 (dynamic, 12 h in 400 ppm CO2/Ar), which is ~8x higher
    from .mgmof74_isotherm import queen
    rows.append(dict(material="MgMOF74", T=298.15, p_bar=4.0e-4, q_exp=float(queen(298.15, 4.0e-4)),
                     source="Queen 2014 Table S3 fit"))
    rows.append(dict(material="MgMOF74", T=298.15, p_bar=4.0e-4, q_exp=1.35, source="Choi 2012 TGA"))
    d = pd.DataFrame(rows)
    models = {"13X": ["13X"], "CALF-20": ["PR:CALF20", "CALF-20"], "MgMOF74": ["PR:MgMOF74"]}
    out = []
    for _, r in d.iterrows():
        for mname in models[r.material]:
            s = sorbents.get(mname)
            out.append(dict(r, model=mname, q_model=float(s.q(r["T"], r.p_bar))))
    o = pd.DataFrame(out)
    o["ratio"] = o.q_model / o.q_exp
    return o


if __name__ == "__main__":
    prisma.register()
    g = gcmc()
    g.to_csv(R.RES / "isotherm_validation_gcmc.csv", index=False)
    pd.set_option("display.width", 250)
    q = lambda s: f"{s.median():+.2f} [{s.quantile(0.1):+.2f}, {s.quantile(0.9):+.2f}]"     # noqa: E731
    print(f"{len(g)} MOFs in both sets ({int(g.fit_ok.sum())} with a good fit); log10(ours / Kim GCMC), median [10-90 %]:")
    # uptake at 40 Pa is what the plant uses; the Henry constants of the fits (1e-9 bar) are kept in the csv only
    print(g[g.fit_ok][["lr_q298", "lr_q220", "extrap_q220"]].apply(q).to_string())
    print("share with |extrapolation change| < 0.3 (factor 2): %.2f" % (g.extrap_q220.abs() < np.log10(2)).mean())
    e = experiment()
    e.to_csv(R.RES / "isotherm_validation_exp.csv", index=False)
    print(e.groupby(["material", "model", "T", "source"]).agg(n=("ratio", "size"), q_exp=("q_exp", "median"),
                                                     ratio_med=("ratio", "median"), ratio_min=("ratio", "min"),
                                                     ratio_max=("ratio", "max")).round(2).to_string())
