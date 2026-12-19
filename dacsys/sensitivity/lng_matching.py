"""LNG cold available to a solar-powered DAC plant.

The resource-based potential (Kim et al. 2025) assumes that all the cold of the regasification capacity reaches DAC.
Four factors reduce it:
  utilisation : terminals send out about 39 % of their capacity (global average 38.6 % in 2024, 40.1 % in 2023;
                IGU World LNG Report 2025; capacity 1 064.7 MTPA at the end of 2024)
  competing   : share of the cold already used at the terminal (air separation, cold power, cold storage): globally
                below 1 % of the potential (Agarwal et al., Energies 2017, 10, 2152), so 0 as base; 0.25 as the upper
                level reported for Japan (Riviera Maritime Media 2016)
  temporal    : the DAC plant runs only in the hours its off-grid energy block supplies (plant.evaluate dispatch),
                while LNG is sent out continuously; cold sent out while the plant is idle is lost unless stored
  seasonal    : measured monthly profiles of LNG imports, per day of the month: Japan 2025 (Ministry of Finance,
                Trade Statistics of Japan; peak / mean 1.20, trough / mean 0.83) and South Korea 2013 (Kong et al.,
                Sustainability 2015, 7, 1690, Table 2; 1.31 / 0.70), shifted by six months for southern sites; flat
                send-out as the reference
For each site the hourly cold demand q(h) (coil duties, kW per kg/s of air, zero when idle) of the best LNG design is
taken from plant.evaluate. A plant of air flow k uses min(k q(h), S(h)) without storage; with a cold store of H hours of
mean send-out the surplus is stored and returned in deficit hours (no losses). Two sizes: peak (k max q = mean S, no
cold shortage) and annual match (k sum q = sum S). The CO2 captured is proportional to the cold used. Outputs:
  u        : share of the cold sent out that the plant uses
  met      : share of the plant's cold demand that is met (1 = the plant runs as dispatched)
  potential: Mt CO2 per year = capacity x utilisation x (1 - competing) x u x 0.886 GJ/t LNG / cold per t CO2
python -m dacsys.sensitivity.lng_matching [--workers N] [--sites all] -> results_dac/study5/lng_matching.csv"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .. import results as R
from .vacuum_pump_cost import configs

CAP_MTPA = 1064.7                       # global regasification capacity, end 2024 (IGU 2025)
UTIL = 0.386                            # global regasification utilisation 2024 (IGU 2025)
GJ_PER_T_LNG = 290.4 / 327.9            # Kim et al. 2025
# monthly LNG imports (kt for Japan 2025, million m3 gas for South Korea 2013), January to December
MONTHLY = {"flat": [1.0] * 12,
           "japan2025": [6641, 5875, 5151, 5374, 4664, 4440, 5267, 5357, 5156, 5782, 4730, 6538],
           "korea2013": [5886, 5537, 5356, 4641, 3739, 3828, 3128, 4131, 3547, 3882, 4483, 5602]}
DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
COMPETING = (0.0, 0.25)
STORE_H = (0.0, 6.0, 12.0, 24.0, 168.0)


def season(lat: float, profile: str, H: int = 8760) -> np.ndarray:
    """Hourly send-out relative to the annual mean from a monthly profile (per day), six months later in the south."""
    per_day = np.array(MONTHLY[profile], float) / np.array(DAYS)
    if lat < 0:
        per_day = np.roll(per_day, 6)
    month = np.repeat(np.arange(12), np.array(DAYS) * 24)[:H]
    s = per_day[month]
    return s / s.mean()


def use(q: np.ndarray, S: np.ndarray, k: float, store_h: float) -> np.ndarray:
    """Hourly cold used by a plant of size k (demand k q) from the supply S with a store of store_h hours of mean
    supply (lossless)."""
    d = k * q
    if store_h <= 0:
        return np.minimum(d, S)
    cap = store_h * S.mean()
    e, out = 0.0, np.empty_like(d)
    for _ in range(2):                                   # second pass starts with the cold stored at the year end
        for h in range(len(d)):
            if S[h] >= d[h]:
                out[h] = d[h]
                e = min(cap, e + S[h] - d[h])
            else:
                take = min(e, d[h] - S[h])
                e -= take
                out[h] = S[h] + take
    return out


def _job(args):
    from .. import climate_sites as cs
    from .. import plant, prisma, study5
    from ..levers import Case, with_
    study5.register()
    prisma.register()
    site, cfg = args
    w = cs.load(site)
    res = plant.resources(w, with_(Case(site=site)).prm)
    rows = []
    for name, (sorb, dry, cold, extra) in cfg.items():
        if cold != "lng":
            continue
        case = with_(Case(site=site), sorbent=sorb, drying=dry, cold=cold, **extra)
        r = plant.evaluate(case, w, res, keep_op=True)
        if r["status"] != "ok":
            rows.append(dict(site=site, config=name, status=r["status"]))
            continue
        L, op = r["L"], r["op"]
        q = np.where(op, L["Q1"] + L["Q2"], 0.0)                            # kW per kg/s air
        cold_t = r["cold_GJ"]                                                # GJ per t CO2
        for A in MONTHLY:
            S = season(w["lat"], A, len(q))
            for size in ("peak", "annual"):
                k = S.mean() / q.max() if size == "peak" else S.sum() / q.sum()
                for H in STORE_H:
                    if size == "peak" and H > 0:
                        continue                                             # no shortage to cover
                    used = use(q, S, k, H)
                    u = used.sum() / S.sum()
                    met = used.sum() / (k * q.sum())
                    for c in COMPETING:
                        pot = CAP_MTPA * UTIL * (1 - c) * u * GJ_PER_T_LNG / cold_t
                        rows.append(dict(site=site, config=name, status="ok", sorbent=sorb, drying=dry,
                                         cold_GJ=cold_t, hours=int(op.sum()), profile=A, size=size, store_h=H,
                                         competing=c, u=u, met=met, potential_Mt=pot,
                                         potential_resource_Mt=CAP_MTPA * GJ_PER_T_LNG / cold_t,
                                         lcoc=r["lcoc"]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sites", default="all")
    a = ap.parse_args()
    cf = configs()
    sites = R.ORDER if a.sites == "all" else a.sites.split(",")
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(_job, [(s, cf[s]) for s in sites]) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(R.RES / ("lng_matching.csv" if a.sites == "all" else "lng_matching_test.csv"), index=False)
    ok = df[df.status == "ok"]
    pd.set_option("display.width", 200)
    base = ok[(ok.competing == 0.0)]
    print(base.groupby(["profile", "size", "store_h"])[["u", "met", "potential_Mt", "potential_resource_Mt"]]
          .median().round(3).to_string())
