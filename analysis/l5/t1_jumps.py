"""L5: T1 decays per shot for prep + one (B) step on 11 modes, from the stored
trajectory runs (no new simulation).

l5.json l5b/<fam>/<s>/steps[j=1]/mean_jump is the mean number of gates with a
T1 jump per trajectory at noise scale s (T1 -> T1/s).  At weak noise the count
is linear in s, so mean_jump / s estimates the decays per shot at the base
noise model (T1 = 60 / 30 us, 0.58 us two-qutrit gates).  At larger s the
excited population is depleted and the ratio falls.  The T1-only family
('T1', no gate errors) is the clean estimate; 'all' is listed for comparison.

Run from the repo root:  python3 analysis/l5/t1_jumps.py
Output: analysis/l5/t1_jumps.json (table on stdout -> t1_jumps.out).
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    d = json.load(open(os.path.join(HERE, "l5.json")))["l5b"]
    rows = []
    for key, v in d.items():
        fam, s = key.split("/")
        if fam not in ("T1", "all"):
            continue
        st = next(x for x in v["steps"] if x["j"] == 1)
        shots = v["n_traj"] * v["spt"]
        mj = st["mean_jump"]
        rows.append(dict(fam=fam, scale=float(s), shots=shots, mean_jump_j1=mj,
                         jumps_per_shot_at_s1=mj / float(s),
                         poisson_se_at_s1=math.sqrt(mj / shots) / float(s)))
    rows.sort(key=lambda r: (r["fam"], r["scale"]))
    t1 = [r["jumps_per_shot_at_s1"] for r in rows if r["fam"] == "T1"]
    out = dict(rows=rows, T1_only_range=[min(t1), max(t1)],
               T1_only_weakest=next(r for r in rows if r["fam"] == "T1"))
    with open(os.path.join(HERE, "t1_jumps.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("| family | s | shots | mean jumps (prep + 1 step) | / s | Poisson se / s |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['fam']} | {r['scale']:g} | {r['shots']} | {r['mean_jump_j1']:.3f} | "
              f"{r['jumps_per_shot_at_s1']:.0f} | {r['poisson_se_at_s1']:.0f} |")
    print(f"\nT1-only: {out['T1_only_range'][0]:.0f}-{out['T1_only_range'][1]:.0f} decays per shot "
          f"(weakest noise s = {out['T1_only_weakest']['scale']:g}: "
          f"{out['T1_only_weakest']['jumps_per_shot_at_s1']:.0f})")


if __name__ == "__main__":
    main()
