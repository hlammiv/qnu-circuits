"""C6c goal 1: merge W^dag of one twirl point with W of the next.

In the kg sequence (order 1, and both sweeps of order 2) consecutive points
meet at  ... X, flags^dag, W, T_1^dag, W^dag, flags, X ...  per register, so the
fixed junction is  J = W^dag T_1^dag W  (backward sweep: W^dag T_1 W) between the
flag layers.  This script measures, on the 11-mode grid:

1. structure of J on the codes D that physical states occupy in the W frame
   (density, whether span(D) is invariant, a few symmetry tests), and of the
   middle factor B = Y^dag T_1^dag Y (sparse: 2x2 blocks, Y the zy reflection);
2. the literal synthesis of J (all |D| columns, Givens elimination);
3. the cheapest possible merged junction: the frames of the points may differ
   (R_k = any unitary with the two prescribed columns T^k chat, T^k shat), so a
   junction only needs TWO prescribed rows, J_k^dag s_i = R_k^dag T^{k+1} e_i.
   It is synthesised with the ladder-aware elimination on the frame space
   (4 momentum trits, flags kept; or 5 trits incl. the flag f, flags merged),
   with the frame's occupied codes protected (keep), tracked over the first
   junctions of a step, best of 7 greedy seeds per junction;
4. the reference: F^dag W T^dag W^dag F per register, C6 W and the C6c W.
Writes junction.json and junction.out (stdout).  About 5 min.

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 3600 \\
      python3 -W ignore analysis/c6c/junction.py > analysis/c6c/junction.out'
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, twirl as TW, twirl_opt as TO, stateprep as SP  # noqa: E402
from qnu.qutrit_sim import Circuit  # noqa: E402

N_JUNCTIONS = 5


def T_codes(tw, nq, n, sign=1):
    """Diagonal of T_1^sign on all 3^nq momentum codes (single-trit phases)."""
    out = np.ones(3 ** nq, dtype=complex)
    for i, c in enumerate(itertools.product(range(3), repeat=nq)):
        th = 0.0
        for cc in range(2):
            for j in range(n):
                b = {0: 0, 1: 1, 2: -1}[c[cc * n + j]]      # as in twirl._T_layer
                th += 2 * np.pi * int(tw.a[cc]) * 3 ** j * b / tw.L
        out[i] = np.exp(1j * sign * th)
    return out


def structure(tw, Wd, n):
    nq = 2 * n
    dim = 3 ** nq
    Wm = TO.W_matrix(Wd, nq)
    ci = [TW._code_index(SP.z1_code(z, n)) for z in tw.modes]
    Tc = T_codes(tw, nq, n)
    if np.abs(Tc[ci] - tw.T(1)).max() > 1e-12:
        raise RuntimeError("T_1 on codes does not match the twirl")
    J = Wm.conj().T @ (Tc.conj()[:, None] * Wm)
    D = np.nonzero(np.abs(Wm.conj().T[:, ci]).sum(1) > 1e-11)[0]
    mask = np.zeros(dim, bool)
    mask[D] = True
    JD = J[np.ix_(D, D)]
    out = {"D": int(len(D)), "nnz_J_on_D": int((np.abs(JD) > 1e-10).sum()), "D2": int(len(D) ** 2),
           "leaves_span_D": float(np.abs(J[:, D][~mask]).max()),
           "J_diag_on_D": bool(np.all(np.abs(JD - np.diag(np.diag(JD))) < 1e-10))}
    return out, J, D, Wm


def literal_cost(J, D, nq, mode):
    allc = list(itertools.product(range(3), repeat=nq))
    steps, _ = TW.synth_isometry([(allc[i], J[:, i]) for i in D], nq, mode)
    return {"steps": len(steps),
            "cost_model": int(sum(TW._step_cost(len(s.ctrls), len(s.lad), mode) for s in steps))}


def emit_cost(steps, NQ, mode):
    m = max([len(s.ctrls) for s in steps] + [0])
    nanc = m if mode == "ft" else max(m - 2, 0)
    C = Circuit(NQ + nanc)
    pool = SP._AncPool(list(range(NQ, NQ + nanc)))
    for st in steps:
        TW._emit(C, st, list(range(NQ)), mode, pool, NQ + nanc)
    c = TW.census(TW.merge_1q(TO.fuse_sums(C)))
    return {"sum": c["sum"], "T": c["T"], "units_ii": c["units_ii"], "n_anc": nanc}


def two_row(tw, Wd, n, NQ, mode, n_j=N_JUNCTIONS, seeds=(None, 0, 1, 2, 3, 4, 5)):
    """Varying-frame junctions J_0..J_{n_j-1} (two prescribed rows each)."""
    nq = 2 * n
    Wm = TO.W_matrix(Wd, nq)
    ci = [TW._code_index(SP.z1_code(z, n)) for z in tw.modes]
    E = np.stack([tw.chat, tw.shat], 1).astype(complex) * np.exp(1j * np.array(Wd.alpha))
    Phi = Wm.conj().T[:, ci]
    allc4 = list(itertools.product(range(3), repeat=nq))
    c1, c2 = Wd.c1, Wd.c2
    if NQ == nq + 1:                          # frame incl. the flag f (flags merged)
        p = Wd.piv
        t3 = 3 - c1[p] - c2[p]
        P5 = np.zeros((3 ** NQ, Phi.shape[1]), dtype=complex)
        cc = list(c1)
        cc[p] = t3
        for i, c in enumerate(allc4):
            d = tuple(cc) + (1,) if c == c1 else tuple(cc) + (2,) if c == c2 else tuple(c) + (0,)
            P5[TW._code_index(d)] += Phi[i]
        Phi = P5
        s = [tuple(cc) + (1,), tuple(cc) + (2,)]
    else:
        s = [c1, c2]
    allc = list(itertools.product(range(3), repeat=NQ))
    sidx = [TW._code_index(x) for x in s]
    rows = []
    for k in range(n_j):
        keep = [allc[i] for i in np.nonzero(np.abs(Phi).sum(1) > 1e-11)[0]]
        Tk1 = tw.T(k + 1)[:, None] * E
        v = Phi @ Tk1
        best = None
        for sd in seeds:
            try:
                steps, ph = TO.synth_isometry_fused(
                    [(s[0], v[:, 0]), (s[1], v[:, 1])], NQ, mode, keep=keep,
                    rng=None if sd is None else np.random.default_rng(sd),
                    noise=0.0 if sd is None else 0.3)
            except RuntimeError:
                continue
            c = emit_cost(steps, NQ, mode)
            key = c["sum"] if mode == "nt" else c["T"] + 2 * c["units_ii"]
            if best is None or key < best[0]:
                best = (key, c, steps, ph)
        _, c, steps, ph = best
        inv = [TW._Step(st.piv, st.lad, st.ctrls, st.V, st.lvl, -st.gamma, st.label)
               for st in reversed(steps)]
        cols = [Phi[:, j].copy() for j in range(Phi.shape[1])]
        for st in inv:
            cols = TW._track(cols, st, NQ)
        Phi = np.stack(cols, 1)
        for j, i in enumerate(sidx):
            Phi[i] *= np.exp(1j * ph[j])
        err = float(np.abs(Phi @ Tk1 - np.eye(3 ** NQ)[:, sidx]).max())
        unit = float(np.abs(Phi.conj().T @ Phi - np.eye(Phi.shape[1])).max())
        rows.append(dict(k=k, steps=len(steps), err=err, unit=unit, support=len(keep), **c))
        print(f"  junction {k}: {len(steps)} steps, {c}, column err {err:.1e}", flush=True)
    return rows


def main():
    tw = TW.build_twirl(grid.modes(3, True))
    n = grid.n_trits_needed(tw.modes)
    res = {"grid": 11, "L": tw.L}
    for mode in ("nt", "ft"):
        r = {}
        for name, Wd in (("C6", TW.build_W(tw, mode)), ("C6c", TO.preset_W(tw, mode))):
            st, J, D, Wm = structure(tw, Wd, n)
            ref = TO.register_cost(tw, Wd, mode, fuse=(name == "C6c"))
            print(mode, name, "J structure", st, flush=True)
            print(mode, name, "reference F^dag W T^dag W^dag F:", ref["point"]["sum"], "SUM",
                  ref["point"]["T"], "T", ref["point"]["units_ii"], "units_ii", flush=True)
            r[name] = {"structure": st, "reference": {k: ref["point"][k] for k in
                                                      ("sum", "T", "units_ii", "depth2")},
                       "flags_sum": ref["flags"]["sum"], "flags_T": ref["flags"]["T"],
                       "W_sum": ref["W"]["sum"], "W_T": ref["W"]["T"]}
            if name == "C6" and mode == "nt":
                r[name]["literal"] = literal_cost(J, D, 2 * n, mode)
                print(mode, name, "literal J synthesis", r[name]["literal"], flush=True)
            for NQ in (2 * n, 2 * n + 1):
                print(mode, name, f"two-row junctions, {NQ}-trit frame", flush=True)
                rows = two_row(tw, Wd, n, NQ, mode)
                r[name][f"two_row_{NQ}"] = rows
        # B = Y^dag T^dag Y in the reflection frame (sparsity)
        Wd = TO.preset_W(tw, mode)
        Ys = Wd.steps[Wd.info["n_P"]:]
        Yd = TW.WData(Ys, Wd.c1, Wd.c2, Wd.piv, (0.0, 0.0), 0, {})
        Ym = TO.W_matrix(Yd, 2 * n)
        ci = [TW._code_index(SP.z1_code(z, n)) for z in tw.modes]
        B = Ym.conj().T @ (T_codes(tw, 2 * n, n).conj()[:, None] * Ym)
        Bp = B[np.ix_(ci, ci)]
        r["B_nnz_on_phys"] = int((np.abs(Bp) > 1e-10).sum())
        r["B_closed_on_phys"] = float(np.abs(B[:, ci]).sum() - np.abs(Bp).sum())
        print(mode, "B = Y^dag T^dag Y on the 11 physical codes: nnz", r["B_nnz_on_phys"],
              "of 121", flush=True)
        res[mode] = r
    with open(os.path.join(HERE, "junction.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
