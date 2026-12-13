"""L3h: the collective (A) step without non-diagonal rotations, priced with
the built phase-gradient (PG) synthesis of L3f.

Variants of the FT (A) step (all exact; analysis/l3h/verify.py):
  C6c    the L3 / L3f circuit: C6c FT W (qnu.twirl_opt.preset_W), SUM fusion,
         merge_1q.  Non-diagonal frames V of W and U_g are priced as 5 PG
         rotations each (L3f PGb/kind5).
  pg     the same operators, every fixed frame emitted as Clifford + diagonal
         words (frames='pg'), then qnu.twirl.sink_diagonals.
  axis   W rebuilt from Clifford-axis steps (build_W_opt(steps='axis'), best
         of analysis/l3h/search.py), frames='pg', sink_diagonals.

Sections (default: all), from the qnu-circuits root, one at a time:
  words   interior / total diagonal counts of the fixed frames (11 modes);
  W       per-register cost of one point and of W (11 / 20 modes);
  census  the order-2 (A) step (kg, walk kinetic, dt = 0.1, M1 params):
          11 modes N = 2, 3, 4 and 20 modes N = 3, all variants; checks
          that C6c reproduces L3 exactly; about 20 min;
  totals  PG T-equivalents per step and to t = 6 (L3f's PGb/kind5 model,
          L3 step counts), (A) / (B), width with the 3b + 1 PG qutrits.

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 3600 \\
      python3 -W ignore analysis/l3h/l3h.py'

Writes l3h.json.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
AN = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "l3h.json")

from qnu import grid, hamiltonians as HM, twirl as TW, twirl_opt as TO  # noqa: E402
from qnu import assembly as AY, kinetic as KN, phasegrad as PG  # noqa: E402
from qnu.qutrit_sim import Circuit  # noqa: E402

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
DT = 0.1
GRIDS = {"11": (3, True), "20": (4, True)}
KEYS = ["sum", "depth2", "T", "t_depth", "zeta9", "single", "general", "nondiag"]
C_Z9 = 39
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def load_mod(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def jload():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def jdump(R):
    with open(OUT, "w") as f:
        json.dump(R, f, indent=1, default=float)


# --------------------------------------------------------------------------
# the W variants
# --------------------------------------------------------------------------
def W_for(tw, g, variant):
    if variant in ("C6c", "pg"):
        if g == "11":
            return TO.preset_W(tw, "ft")
        s = json.load(open(os.path.join(AN, "c10f", "c10f.json")))["wsearch"]["z4-flux/ft"]
        return TO.build_W_opt(tw, "ft", c1=tuple(s["c1"]), c2=tuple(s["c2"]),
                              col_order=list(s["col_order"]), seed=s["seed"], noise=s["noise"])
    b = json.load(open(os.path.join(HERE, f"search_{g}.json")))["best"]
    return TO.build_W_opt(tw, "ft", c1=tuple(b["c1"]), c2=tuple(b["c2"]),
                          col_order=list(b["col_order"]), seed=b["seed"],
                          noise=0.0 if b["seed"] is None else 0.1, steps="axis",
                          rot_weight=b["rot_weight"])


FRAMES = {"C6c": ("nondiag", False), "pg": ("pg", True), "axis": ("pg", True)}


def step_census(tw, N, Wd, variant):
    """As analysis/c6c/costs.py step_census (order 2, kg, fused bodies, walk
    kinetic, census after merge_1q), with the L3h frames and sink."""
    frames, sink = FRAMES[variant]
    n = grid.n_trits_needed(tw.modes)
    L = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    bodies = AY.point_bodies(tw, P, DT, N, "ft", 2, Wd, L, "kg", frames=frames)
    bodies = {k: TO.fuse_sums(v) for k, v in bodies.items()}
    C = AY._kin(tw, P, DT, L, "walk", KN.find_walk(tw.modes, n))
    for _ in range(tw.L - 1):
        C.extend(bodies["fwd"])
    C.extend(bodies["mid"])
    for _ in range(tw.L - 1):
        C.extend(bodies["bwd"])
    if sink:
        C = TW.sink_diagonals(C)
    c = TW.census(TW.merge_1q(C))
    return {k: c[k] for k in KEYS}, L.k


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------
def sec_words(R):
    tw = TW.build_twirl(grid.modes(*GRIDS["11"]))
    Wd = TO.preset_W(tw, "ft")
    rows = []
    for i, st in enumerate(Wd.steps):
        if st.ctrls:
            w = PG.df_column(st.V[:, st.lvl])
            kind = "controlled: A, A^dag"
        else:
            Pm = np.diag(np.exp(1j * st.gamma * (np.arange(3) == st.lvl)))
            w = PG.df_gate(st.V @ Pm @ st.V.conj().T)
            kind = "uncontrolled: one gate"
        nlev = int(np.sum(np.abs(st.V[:, st.lvl]) > 1e-12))
        rows.append(dict(step=i, kind=kind, levels=nlev, ctrls=len(st.ctrls), **PG.word_counts(w)))
    U = {}
    for name, g in (("U2^dag", None), ("U3^dag U2", None), ("U3", None)):
        U2, U3 = TW._ug(Wd.alpha, 1), TW._ug(Wd.alpha, 2)
        M = {"U2^dag": U2.conj().T, "U3^dag U2": U3.conj().T @ U2, "U3": U3}[name]
        U[name] = PG.word_counts(PG.df_gate(M))
    Wa = W_for(tw, "11", "axis")
    ax = [dict(step=i, ctrls=len(st.ctrls), rotations=len(st.ops) if st.ops else None)
          for i, st in enumerate(Wa.steps)]
    R["words"] = {"C6c_W_steps_pg": rows, "U_pieces": U, "axis_W_steps": ax}
    for r in rows:
        log("pg word", r)
    log("U pieces", U)
    log("axis steps", ax)


def sec_W(R):
    out = {}
    for g in ("11", "20"):
        tw = TW.build_twirl(grid.modes(*GRIDS[g]))
        for variant in ("C6c", "pg", "axis"):
            if g == "20" and variant == "pg":
                continue
            Wd = W_for(tw, g, variant)
            frames, sink = FRAMES[variant]
            c = TO.register_cost(tw, Wd, "ft", frames=frames, sink=sink)
            out[f"{g} {variant}"] = dict(
                point={k: int(c["point"][k]) for k in KEYS if k in c["point"]},
                W={k: int(c["W"][k]) for k in KEYS if k in c["W"]},
                W_steps=len(Wd.steps), n_anc=Wd.n_anc, flag_ctrls=Wd.info.get("flag_ctrls"),
                axis_rotations=Wd.info.get("axis_rotations"), L=tw.L, M=tw.M)
            log("W", g, variant, out[f"{g} {variant}"])
    R["W"] = out


def sec_census(R):
    L3 = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
    ref = {(r["case"], r["N"]): r for r in L3["L3a"]}
    out = R.get("census", {})
    jobs = [("11", N, v) for v in ("C6c", "pg", "axis") for N in (2, 3, 4)] + \
           [("20", 3, "C6c"), ("20", 3, "pg"), ("20", 3, "axis")]
    tws = {}
    for g, N, variant in jobs:
        if f"{g} N{N} {variant}" in out:
            continue
        if variant == "axis" and not os.path.exists(os.path.join(HERE, f"search_{g}.json")):
            log("census", g, N, variant, "skipped: no search file yet")
            continue
        if g not in tws:
            tws[g] = TW.build_twirl(grid.modes(*GRIDS[g]))
        tw = tws[g]
        Wd = W_for(tw, g, variant)
        t0 = time.time()
        c, k = step_census(tw, N, Wd, variant)
        out[f"{g} N{N} {variant}"] = dict(c, qutrits=k, L=tw.L, s=round(time.time() - t0, 1))
        log("census", g, N, variant, out[f"{g} N{N} {variant}"])
        if variant == "C6c":
            case = "(A) 11 flux, C6c" if g == "11" else "(A) 20 flux, C10f"
            r = ref.get((case, N))
            if r is not None:
                for key in ("sum", "T", "zeta9", "single", "general", "nondiag"):
                    assert c[key] == r[f"ft_{key}"], (g, N, key, c[key], r[f"ft_{key}"])
                log("census", g, N, "C6c reproduces L3 exactly")
        R["census"] = out
        jdump(R)
    # NT is untouched: the options act on FT frames only
    tw = TW.build_twirl(grid.modes(*GRIDS["11"]))
    Wn = TO.preset_W(tw, "nt")
    n = grid.n_trits_needed(tw.modes)
    L = TW.make_layout(3, n, max(Wn.n_anc, 2 * n - 1))
    b0 = AY.point_bodies(tw, P, DT, 3, "nt", 2, Wn, L, "kg")
    R["nt_unchanged"] = {"note": "frames / steps options are FT-only; NT bodies are built by the "
                                 "unchanged default path", "N3_fwd_sum": TW.census(
                                     TO.fuse_sums(b0["fwd"]))["sum"]}


def sec_totals(R):
    l3f = load_mod("l3f_mod", os.path.join("l3f", "l3f.py"))
    L3 = json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]
    F = json.load(open(os.path.join(AN, "l3f", "l3f.json")))["totals"]["rows"]
    Bref = {(r["case"], r["N"], r["eps"]): r for r in F}
    ext = {r["N"]: r for r in L3["L3b"]["rows"]}
    nst = {(r["case"], r["N"], r["eps"]): r["n_steps"] for r in L3["totals"]}
    cen = R["census"]
    rows = []
    def key(k):
        g, N, v = k.split()
        return g, int(N[1:]), v

    for g, N, variant in sorted(key(k) for k in cen):
        c = cen[f"{g} N{N} {variant}"]
        case = f"(A) {g}"
        for eps in (1e-2, 1e-3):
            n = nst[(case, N, eps)]
            prepT = ext[N]["antisym"]["T"]
            tot, delta, b, Tg, Ts, phi = l3f.teq_built(c, n, prepT, eps)
            rot5 = c["single"] + c["general"] + 5 * c["nondiag"]
            per_step = c["T"] + C_Z9 * c["zeta9"] + (c["general"] + 5 * c["nondiag"]) * Tg + \
                c["single"] * Ts
            B = Bref.get(("(B) 11 walk" if g == "11" else "(B) 20", N, eps))
            row = dict(grid=g, N=N, variant=variant, eps=eps, n_steps=n, rotations_kind5=rot5,
                       nondiag=c["nondiag"], Teq_step=per_step, Teq_total=tot, delta=delta, b=b,
                       T_gen=Tg, T_single=Ts, pg_qutrits=3 * b + 1, A_qutrits=c["qutrits"],
                       width_total=c["qutrits"] + 3 * b + 1,
                       rot_share_T=1 - (c["T"] + C_Z9 * c["zeta9"]) / per_step)
            if B is not None:
                row["B_Teq_total"] = B["Teq_PGb_kind5"]
                row["A_over_B"] = tot / B["Teq_PGb_kind5"]
                row["B_b"] = B["b_PGb_kind5"]
            if variant == "C6c":
                ref = Bref.get((case, N, eps))
                if ref is not None:
                    row["L3f_Teq_total"] = ref["Teq_PGb_kind5"]
                    assert abs(tot / ref["Teq_PGb_kind5"] - 1) < 1e-9, (N, eps, tot, ref)
            rows.append(row)
    for r in rows:
        base = [x for x in rows if x["grid"] == r["grid"] and x["N"] == r["N"]
                and x["eps"] == r["eps"] and x["variant"] == "C6c"][0]
        r["gain_total"] = base["Teq_total"] / r["Teq_total"]
        r["gain_rotations"] = base["rotations_kind5"] / r["rotations_kind5"]
    # (B) widths: L3 serial qutrits + its PG register
    wB = {}
    for N in (3, 4):
        e = ext[N]
        B = Bref[("(B) 11 walk", N, 1e-3)]
        wB[N] = dict(B_qutrits=e["qutrits_B_serial"], pg_qutrits=3 * B["b_PGb_kind5"] + 1,
                     total=e["qutrits_B_serial"] + 3 * B["b_PGb_kind5"] + 1)
    R["totals"] = {"rows": rows, "B_width": wB, "zeta9_T_assumed": C_Z9,
                   "note": "PGb/kind5 (L3f): single -> T_single(delta), general -> T_gen(delta), "
                           "nondiag -> 5 T_gen(delta); delta = eps / (n rotations + 40)"}
    for r in rows:
        if r["eps"] == 1e-3:
            log("totals", r["grid"], r["N"], r["variant"], f"rot5 {r['rotations_kind5']}",
                f"Teq/step {r['Teq_step']:.3e} total {r['Teq_total']:.3e} gain {r['gain_total']:.2f}",
                f"A/B {r.get('A_over_B', float('nan')):.1f} b {r['b']} width {r['width_total']}")


def main(argv):
    secs = argv[1:] or ["words", "W", "census", "totals"]
    R = jload()
    for s in secs:
        globals()[f"sec_{s}"](R)
        jdump(R)


if __name__ == "__main__":
    main(sys.argv)
