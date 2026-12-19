"""Free heat exchangers, re-optimised.

The Monte Carlo heat-exchanger threshold is first order with the design kept, so it is a lower bound. This run sets the
installed cost of every heat exchanger (recuperator, regenerators, coils, LNG exchangers) to zero and re-optimises the
plant, with the same cases as the heat-exchanger scenarios of extra_runs part A: 13X and Mg-MOF-74 with LNG cold
(freeze-out or condensation, recuperator approach 3, 8, 20 K or none) and, without LNG, the best MOF of the base case
at each site with five dryer and cold-source combinations and 13X with freeze-out and a heat pump.

python -m dacsys.sensitivity.free_heat_exchangers --workers 23   ->  results_dac/study5/free_heat_exchangers.csv
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from .. import extra_runs as X
from ..results import RES

OUT = RES / "free_heat_exchangers.csv"
SCEN = {"hx0": dict(c_hx_area=0.0)}


def tasks():
    base = [t for t in X.tasks("A") if t["scenario"] == "base"]
    out = []
    for sc, kw in SCEN.items():
        for t in base:
            out.append(dict(t, scenario=sc, prm=kw, part="A"))
    return out


def run(workers):
    tk = tasks()
    tk.sort(key=lambda x: (str(x["sorbent"]), str(x["place"])))
    batches = [tk[i:i + 10] for i in range(0, len(tk), 10)]
    t0, rows = time.time(), []
    print(f"{len(tk)} cases in {len(batches)} batches", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(X._job, b) for b in batches]
        for k, f in enumerate(as_completed(futs)):
            rows += f.result()
            print(f"{k + 1} / {len(batches)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    run(ap.parse_args().workers)
