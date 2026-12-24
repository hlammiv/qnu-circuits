"""L3i2 junctions in pg-frame form (L3h): the input of the batched (cross-register)
qutrit rotation count.

For the first `nj` junctions of a grid (l3i2.py search, same settings as the sweep),
each junction is emitted twice:
  * frames='nondiag' (the headline census: non-diagonal gates V, V^dag per step);
  * frames='pg' (L3h): every non-exact piece is a single-qutrit diagonal inside a
    Clifford + diagonal word (A^dag, controlled phase, A per step), then
    twirl.sink_diagonals.
In pg form every non-exact gate of a register is a diagonal with fixed angles, the
same on all N registers, so it can be applied to all registers at once by level
counting (see analysis/q2c/batch.py).  The U_g frames of the point (U2^dag, U3^dag U2,
U3) are counted as phasegrad.df_gate words.
Output parts/pg_<grid>.json.  Run from the qnu-circuits root:
  python3 analysis/l3i/l3i2_pg.py --grid=11 --pair=10 --nj=4 --runs=8 --beams=4 \
      --width=40 --expand=6 --wseeds=16 --procs=2
"""
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a.startswith("--")]
spec = importlib.util.spec_from_file_location("l3i2", os.path.join(HERE, "l3i2.py"))
M = importlib.util.module_from_spec(spec)
sys.modules["l3i2"] = M
spec.loader.exec_module(M)
M.L3.GRIDS.update({"35": (5, True), "48": (4, False), "50": (6, True)})
TW, TO = M.TW, M.TO
from qnu import phasegrad as PGm  # noqa: E402

opts = M.opts
log = M.log
FT = ("T", "zeta9", "single", "general", "nondiag")


def census_pg(G, n, n_anc):
    nq = 2 * n
    L = TW.make_layout(1, n, max(n_anc, 2 * n - 1))
    Wd = TW.WData(G, None, None, None, (0.0, 0.0), n_anc, {})
    Wloc = TW.W_circuit(Wd, list(range(nq)), list(range(nq, nq + n_anc)), nq + n_anc, "ft", frames="pg")
    C = M.L3.SP.remap(Wloc, {**{q: L.mom(0)[q] for q in range(nq)},
                             **{nq + i: L.anc[0][i] for i in range(n_anc)}}, L.k)
    C = TW.sink_diagonals(TW.merge_1q(TO.fuse_sums(C)))
    c = TW.census(C)
    return {k: int(c[k]) for k in FT}


def main():
    g = opts["grid"]
    pi = int(opts["pair"])
    nj = int(opts.get("nj", 4))
    tw, n = M.grid_setup(g)
    M.CTX_set(tw=tw, n=n, s=None)
    pool = M._Pool(int(opts.get("procs", 2)))
    S = M.Search(tw, n, pool)
    a, b = M.L3.special_pairs(tw, n)[pi]
    t0 = time.time()
    Wteq, Wd, _ = S.best_W(a, b, int(opts.get("wseeds", 16)))
    Phi = S.start(Wd)
    Js, _, _, rows = S.sweep(Phi, int(opts.get("runs", 8)), 1, 0, n_junctions=nj, log_every=1)
    pool.close()
    out_rows = []
    for G, r in zip(Js, rows):
        pg = census_pg(G, n, M.L3.n_anc_of(G))
        out_rows.append(dict(k=r["k"], steps=r["steps"], nondiag_form={k: int(r[k]) for k in FT}, pg_form=pg))
        log(f"[pg] junction {r['k']}: nondiag form {out_rows[-1]['nondiag_form']}  pg form {pg}")
    frames = {}
    try:
        al = Wd.alpha
        U2, U3 = TW._ug(al, 1), TW._ug(al, 2)
        for name, U in (("U2^dag", U2.conj().T), ("U3^dag U2", U3.conj().T @ U2), ("U3", U3)):
            frames[name] = PGm.word_counts(PGm.df_gate(U))
    except Exception as e:                       # noqa: BLE001
        frames["error"] = str(e)
    mean = {f: {k: float(np.mean([r[f][k] for r in out_rows])) for k in FT} for f in ("nondiag_form", "pg_form")}
    M.put(f"pg_{g}.json", dict(grid=g, M=tw.M, L=tw.L, n=n, pair=pi, nj=nj, rows=out_rows, mean=mean,
                               U_frames_pg=frames, s=round(time.time() - t0, 1)))
    log(f"[pg] grid {g}: mean {mean}; U frames {frames}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
