"""Print the RESULTS.md tables from l4f.json (run l4f.py merge first) -> tables.out"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "l4f.json")))
rows = D["rows"]
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))


def get(**kw):
    chain = kw.pop("chain", None)
    r = [x for x in rows if all(x.get(k) == v for k, v in kw.items())]
    if chain is not None:
        r = [x for x in r if x["kind"].startswith("chain") == chain]
    return r


def f(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


Ns = sorted({r["N"] for r in get(mu=0.3, chain=True)})
p("## part 3: S_FK, chain states, mu = 0.3, late = [500, 1000]")
for st in ("emu", "emt", "ee", "coh"):
    p(f"\n### state {st}")
    p("| | " + " | ".join(f"N = {N}" for N in Ns) + " |")
    p("|---|" + "---|" * len(Ns))
    r0 = {N: get(H="A", N=N, mu=0.3, state=st, chain=True) for N in Ns}
    p("| S_FK(t = 0) | " + " | ".join(f(r0[N][0]["fk0"]["S"]) if r0[N] else "–" for N in Ns) + " |")
    for H in ("A", "B03", "B0", "F"):
        rr = {N: get(H=H, N=N, mu=0.3, state=st, chain=True) for N in Ns}
        p(f"| {H} late | " + " | ".join(f(rr[N][0]["fk_wlate"]["S"]) if rr[N] else "–" for N in Ns) + " |")
    p("| (A) late / shell | " + " | ".join(
        f(r0[N][0]["fk_wlate"]["S"] / r0[N][0]["shell"]["fk_S"]) if r0[N] and "shell" in r0[N][0] else "–"
        for N in Ns) + " |")
    rr = {N: get(H="F", N=N, mu=0.3, state=st, chain=True) for N in Ns}
    p("| F late / Haar_fwd | " + " | ".join(
        f(rr[N][0]["fk_wlate"]["S"] / rr[N][0]["haar_fwd"]["fk_S"]) if rr[N] else "–" for N in Ns) + " |")
    p("| Haar sector / Haar_fwd | " + " | ".join(
        f"{r0[N][0]['haar']['fk_S']:.2f} / {rr[N][0]['haar_fwd']['fk_S']:.2f}" if r0[N] and rr[N] else "–"
        for N in Ns) + " |")
    for H in ("A", "B03", "B0", "F"):
        rr = {N: get(H=H, N=N, mu=0.3, state=st, chain=True) for N in Ns}
        p(f"| t50(S_FK) {H} | " + " | ".join(f(rr[N][0]["t50_fk"], 1) if rr[N] else "–" for N in Ns) + " |")

p("\n### decomposition at the largest N, late: H(p_lambda) / stat / in-irrep")
N = max(Ns)
for st in ("emu", "emt", "ee", "coh"):
    s = []
    for H in ("A", "B03", "B0", "F"):
        r = get(H=H, N=N, mu=0.3, state=st, chain=True)
        if r:
            w = r[0]["fk_wlate"]
            s.append(f"{H}: {w['H']:.2f} / {w['stat']:.2f} / {w['inn']:.2f}")
    r = get(H="A", N=N, mu=0.3, state=st, chain=True)
    if r:
        w0 = r[0]["fk0"]
        s.append(f"t=0: {w0['H']:.2f} / {w0['stat']:.2f} / {w0['inn']:.2f}")
        if "shell" in r[0]:
            sh = r[0]["shell"]
            s.append(f"shell(A): {sh['fk_H']:.2f} / {sh['fk_stat']:.2f} / {sh['fk_inn']:.2f}")
    p(f"- {st}: " + "; ".join(s))

p("\n## part 1: random states (12 per N), late = [500, 1000]; median [min, max]")
mus = sorted({r["mu"] for r in get(chain=False)})
for H in ("A", "F"):
    for q, lab in (("mode", "S_mode(x1) / shell"), ("fk", "S_FK / shell"), ("drift", "S_mode late − [100,200] (nats)"),
                   ("fkdrift", "S_FK late − [100,200]"), ("haar", "S_mode(x1) / Haar"),
                   ("fkhaar", "S_FK / Haar")):
        p(f"\n### {H}: {lab}")
        Nr = sorted({r["N"] for r in get(H=H, chain=False)})
        p("| μ | " + " | ".join(f"N = {N}" for N in Nr) + " |")
        p("|---|" + "---|" * len(Nr))
        for mu in mus:
            cells = []
            for N in Nr:
                rr = [r for r in get(H=H, N=N, mu=mu, chain=False) if "shell" in r]
                if not rr:
                    cells.append("–"); continue
                if q == "mode":
                    v = [r["mode_wlate"]["x1"] / r["shell"]["mode_x1"] for r in rr]
                elif q == "fk":
                    v = [r["fk_wlate"]["S"] / r["shell"]["fk_S"] for r in rr]
                elif q == "drift":
                    v = [r["mode_wlate"]["x1"] - r["mode_w100"]["x1"] for r in rr]
                elif q == "fkdrift":
                    v = [r["fk_wlate"]["S"] - r["fk_w100"]["S"] for r in rr]
                elif q == "fkhaar":
                    ref = (lambda r: r["haar"]["fk_S"]) if H != "F" else (lambda r: r["haar_fwd"]["fk_S"])
                    v = [r["fk_wlate"]["S"] / ref(r) for r in rr]
                else:
                    ref = (lambda r: r["haar"]["mode_x1"]) if H != "F" else (lambda r: r["haar_fwd"]["mode_x1"])
                    v = [r["mode_wlate"]["x1"] / ref(r) for r in rr]
                cells.append(f"{np.median(v):.2f} [{min(v):.2f}, {max(v):.2f}] ({len(v)})")
            p(f"| {mu} | " + " | ".join(cells) + " |")

p("\n## part 2: N = 8 chain states, mu = 0.3")
N = 8
p("| H | state | S [100,200] → late | S_K late | S_mode(x1) [100,200] → late | / Haar | / own shell | S_FK late |")
p("|---|---|---|---|---|---|---|---|")
for st in ("emu", "emt", "coh", "ee"):
    for H in ("A", "B03", "B0", "F"):
        r = get(H=H, N=N, mu=0.3, state=st, chain=True)
        if not r:
            continue
        r = r[0]
        ref = r["haar"]["mode_x1"] if H != "F" else r["haar_fwd"]["mode_x1"]
        p(f"| {H} | {st} | {r['S_w100']:.2f} → {r['S_wlate']:.2f} | {r['SK_wlate']:.2f} | "
          f"{r['mode_w100']['x1']:.2f} → {r['mode_wlate']['x1']:.2f} | {r['mode_wlate']['x1'] / ref:.2f} | "
          f"{r['mode_wlate']['x1'] / r['shell']['mode_x1']:.2f} | {r['fk_wlate']['S']:.2f} |")
p("\nshell values used (S_mode x1): " + "; ".join(
    f"{H}: " + ", ".join(f"{r['state']} {r['shell']['mode_x1']:.2f}" for r in get(H=H, N=8, mu=0.3, chain=True))
    for H in ("A", "B03", "B0", "F")))

open(os.path.join(HERE, "tables.out"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
