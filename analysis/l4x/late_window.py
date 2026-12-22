"""L4b / L4c: late-time mode entropy of the single-flavor chain states in
narrower windows than l4x.json stores (no new simulation).

For the 11-mode (A) chain runs to t = 1000 at mu = 0.3 (parts/g11_A_N*_mu0.3_
t1000_chain*.json), the mean fermionic mode-bipartition entropy S_mode (every
cut; x1 is the l4 cut) over t in [100, 200], [250, 500], [500, 750] and
[750, 1000], for the states ee (all e) and coh ((e + mu)/sqrt 2), with the
ratio of the [750, 1000] value to the energy-shell value (shell 'sigE' and
'narrow') and to the sector Haar value.  Also the 20-mode (A) all-e S_mode
over Haar at t in [100, 200] (l4x.json rows, g20) against 11 modes in the same
window.

Run from the repo root:  python3 analysis/l4x/late_window.py
Output: analysis/l4x/late_window.json (table on stdout -> late_window.out).
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS = {"100-200": (100, 200), "250-500": (250, 500), "500-750": (500, 750), "750-1000": (750, 1000)}
STATES = ("ee", "coh")


def main():
    out = {"g11_A_mu0.3_t1000": [], "g20_vs_g11_w100": []}
    for fn in sorted(glob.glob(os.path.join(HERE, "parts", "g11_A_N*_mu0.3_t1000_chain*.json"))):
        d = json.load(open(fn))
        for st in STATES:
            if st not in d["states"]:
                continue
            r = d["states"][st]
            tm = np.array(r["t_mode"])
            row = dict(N=d["N"], state=st, part=os.path.basename(fn), windows={})
            for lab, (a, b) in WINDOWS.items():
                m = (tm >= a) & (tm <= b)
                row["windows"][lab] = {c: float(np.mean(np.array(v)[m])) for c, v in r["S_mode"].items()}
                row["windows"][lab]["n_t"] = int(m.sum())
            late = row["windows"]["750-1000"]
            cuts = list(r["S_mode"])
            row["over_haar_750"] = {c: late[c] / d["ref"]["haar_sector"][f"mode_{c}"] for c in cuts}
            for sh in ("sigE", "narrow"):
                if sh in r.get("shell", {}):
                    row[f"over_shell_{sh}_750"] = {c: late[c] / r["shell"][sh][f"mode_{c}"] for c in cuts
                                                   if f"mode_{c}" in r["shell"][sh]}
            out["g11_A_mu0.3_t1000"].append(row)
    out["g11_A_mu0.3_t1000"].sort(key=lambda r: (r["state"], r["N"]))
    rows = json.load(open(os.path.join(HERE, "l4x.json")))["rows"]
    for r in rows:
        if r["H"] == "A" and r["state"] == "ee" and r["mu"] == 0.3 and r["grid"] in ("g11", "g20") \
                and "mode_w100" in r and r["kind"].startswith("chain"):
            out["g20_vs_g11_w100"].append(dict(grid=r["grid"], N=r["N"], tmax=r["tmax"],
                                               S_mode_x1=r["mode_w100"]["x1"],
                                               over_haar_x1=r["mode_w100"]["x1"] / r["haar"]["mode_x1"]))
    out["g20_vs_g11_w100"].sort(key=lambda r: (r["grid"], r["N"], r["tmax"]))
    json.dump(out, open(os.path.join(HERE, "late_window.json"), "w"), indent=1)

    print("11 modes, (A), mu = 0.3: S_mode (cut x1) mean over t windows; [750, 1000] / shell, / Haar")
    print("| state | N | " + " | ".join(WINDOWS) + " | /shell sigE | /shell narrow | /Haar | all cuts /shell sigE |")
    print("|---|---|" + "---|" * (len(WINDOWS) + 4))
    for r in out["g11_A_mu0.3_t1000"]:
        w = " | ".join(f"{r['windows'][k]['x1']:.2f}" for k in WINDOWS)
        sg = r.get("over_shell_sigE_750", {})
        nr = r.get("over_shell_narrow_750", {})
        allc = f"{min(sg.values()):.2f}-{max(sg.values()):.2f}" if sg else "-"
        print(f"| {r['state']} | {r['N']} | {w} | {sg.get('x1', float('nan')):.2f} | "
              f"{nr.get('x1', float('nan')):.2f} | {r['over_haar_750']['x1']:.2f} | {allc} |")
    print("\nall e, (A), mu = 0.3, t in [100, 200]: S_mode(x1) / Haar")
    for r in out["g20_vs_g11_w100"]:
        print(f"  {r['grid']} N = {r['N']} (tmax {r['tmax']:g}): {r['S_mode_x1']:.3f}  / Haar {r['over_haar_x1']:.2f}")


if __name__ == "__main__":
    main()
