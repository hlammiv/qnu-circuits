"""L5b: fidelity decay per Trotter step, -d ln F / d(step), from the stored
trajectory runs (no new simulation).  The same fit as panel (g) of plot.py:
per (family, s), a straight line through ln F(j) over the steps j with
F > 0.01 (one point: -ln F / j).  Divided by s it is the decay rate at the base
noise model (s = 1: p2 = 2.7e-2, T1 = 60 / 30 us).

Run from the repo root:  python3 analysis/l5/decay_fit.py
Output: analysis/l5/decay_fit.json (table on stdout -> decay_fit.out).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def rate(v):
    F = np.array([s["F"] for s in v["steps"]])
    j = np.array([s["j"] for s in v["steps"]])
    ok = F > 0.01
    if ok.sum() >= 2:
        return float(-np.polyfit(j[ok], np.log(F[ok]), 1)[0]), int(ok.sum())
    if ok.sum() == 1:
        return float(-np.log(F[ok][0]) / j[ok][0]), 1
    return None, 0


def main():
    L = json.load(open(os.path.join(HERE, "l5.json")))["l5b"]
    rows = []
    for key, v in L.items():
        r, n = rate(v)
        if r is None:
            continue
        rows.append(dict(key=key, fam=v["fam"], scale=float(v["scale"]), n_points=n,
                         rate=r, rate_over_s=r / float(v["scale"])))
    rows.sort(key=lambda r: (r["fam"], r["scale"]))
    rng = {}
    for fam in sorted({r["fam"] for r in rows}):
        x = [r["rate_over_s"] for r in rows if r["fam"] == fam]
        rng[fam] = [min(x), max(x)]
    json.dump(dict(rows=rows, rate_over_s_range=rng), open(os.path.join(HERE, "decay_fit.json"), "w"),
              indent=1)
    print("| family | s | points | -d ln F / step | / s |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['fam']} | {r['scale']:g} | {r['n_points']} | {r['rate']:.4g} | {r['rate_over_s']:.1f} |")
    print()
    for fam, (a, b) in rng.items():
        print(f"{fam}: ({a:.0f}-{b:.0f}) s")


if __name__ == "__main__":
    main()
