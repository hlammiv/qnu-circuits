"""Markdown tables for RESULTS.md from c5j.json (verified) and search_*.json
(search counts).

  python3 analysis/c5j/tables.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "c5j.json")))
WIN = ("0.0", "0.3", "1.0")
VARS = ("c5h", "order", "auto", "auto+order", "c5j")


def pair():
    pr = R["pair"]
    print("| ΔE_tol | variant | NT SUM | NT depth | D_j SUM | FT SUM | FT T | rotations | max err |")
    print("|---|---|---|---|---|---|---|---|---|")
    for dE in WIN:
        for v in VARS + ("free",):
            n = pr.get(f"{dE}/nt/{v}")
            f = pr.get(f"{dE}/ft/{v}")
            if n is None:
                continue
            fs = f"{f['total']['sum']} | {f['total']['T']}" if f else "– | –"
            err = max(n["err"], f["err"] if f else 0)
            print(f"| {dE} | {v} | {n['total']['sum']} | {n['total']['depth2']} | "
                  f"{n['label_sum']} | {fs} | {n['total']['rot']} | {err:.1e} |")


def detail():
    pr = R["pair"]
    print("| ΔE_tol | variant | flag SUM per side | D_j lines | labels (free) | trees (order, fit) | frame |")
    print("|---|---|---|---|---|---|---|")
    for dE in WIN:
        for v in VARS:
            n = pr.get(f"{dE}/nt/{v}")
            if n is None:
                continue
            fl = "/".join(str(x["cost"]) for x in n["flags"])
            lb = "/".join(f"{a}({b})" if a is not None else "–" for a, b in
                          zip(n["labels"], n["free_labels"]))
            sp = "; ".join("".join(map(str, s[0])) + (f" {s[1]}" if len(s) > 1 else "")
                           if isinstance(s[0], list) else "".join(map(str, s)) for s in n["spec"])
            print(f"| {dE} | {v} | {fl} | {'/'.join(map(str, n['label_lines']))} | {lb} | "
                  f"{sp} | {n.get('frame') or '–'} |")


def step():
    st = R["step"]
    print("| N | ΔE_tol | NT SUM C5h → C5j | NT depth | FT SUM | FT T C5h → C5j | rotations | "
          "max err (3 steps) |")
    print("|---|---|---|---|---|---|---|---|")
    for N in (3, 4):
        for dE in WIN:
            a, b = st.get(f"N{N}/{dE}/c5h nt"), st.get(f"N{N}/{dE}/c5j nt")
            c, d = st.get(f"N{N}/{dE}/c5h mbu"), st.get(f"N{N}/{dE}/c5j mbu")
            if None in (a, b, c, d):
                continue
            g = lambda r, k: int(r["per_step"][k])
            err = max(r["compiled_vs_classical"] for r in (a, b, c, d))
            print(f"| {N} | {dE} | {g(a, 'sum')} → **{g(b, 'sum')}** ({g(b, 'sum') / g(a, 'sum'):.2f}×) | "
                  f"{g(a, 'depth2')} → {g(b, 'depth2')} | {g(c, 'sum')} → {g(d, 'sum')} | "
                  f"{g(c, 'T')} → **{g(d, 'T')}** ({g(d, 'T') / g(c, 'T'):.2f}×) | "
                  f"{g(a, 'rot')} → {g(b, 'rot')} | {err:.1e} |")


def search():
    print("| ΔE_tol | flag-aware order | + auto, D in objective | best frame (auto) | "
          "frames tried |")
    print("|---|---|---|---|---|")
    for dE in WIN:
        o = {m: json.load(open(os.path.join(HERE, f"search_order_{dE}_{m}.json")))
             for m in ("fixed", "auto")}
        F = json.load(open(os.path.join(HERE, f"search_frames_{dE}_auto_best.json")))
        best = min(F.items(), key=lambda kv: kv[1]["sum"])
        print(f"| {dE} | {o['fixed']['sum']} | {o['auto']['sum']} | {best[1]['sum']} "
              f"({best[0]}) | {len(F)} (SUM {min(r['sum'] for r in F.values())}–"
              f"{max(r['sum'] for r in F.values())}) |")


for f in (pair, detail, step, search):
    print(f"\n### {f.__name__}\n")
    f()
