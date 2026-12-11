"""Print the markdown tables of RESULTS.md from dynamics_*.json.

  python3 analysis/l1i/tables.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"none": "none", "layers-cyclic": "layers, rotated (5)", "a4": "**a4 (12)**",
         "a4-pal": "a4-pal (24)", "alt": "A_5 palindrome (120)"}


def load(sec):
    out = {}
    for suf in ("", "_A", "_B0.3"):
        p = os.path.join(HERE, f"dynamics_{sec}{suf}.json")
        if os.path.exists(p):
            out.update(json.load(open(p)))
    return out


for sec in ("m11", "g5"):
    R = load(sec)
    for case, d in R.items():
        runs = d["runs"]
        dts = sorted({float(x) for r in runs.values() for x in r}, reverse=True)
        print(f"\n{sec} {case}\n")
        print("| schedule (cycle length) | " + " | ".join(f"δt = {x:g}" for x in dts) + " |")
        print("|---|" + "---|" * len(dts))
        for s, lab in NAMES.items():
            if s not in runs:
                continue
            cells = []
            for x in dts:
                r = runs[s].get(str(x))
                cells.append(f"{r['leak_max']:.1e} ({r['errA_T']:.1e})" if r else "")
            print(f"| {lab} | " + " | ".join(cells) + " |")
