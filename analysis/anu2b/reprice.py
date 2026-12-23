"""ANU2b reprice: the nu-nubar twirl point of ANU2 with the NT beam W (qnu.ntbeam)
in place of the C6c preset W.  11 modes, NT SUM census on built point circuits.

Run from the qnu-circuits root:  python3 analysis/anu2b/reprice.py
Writes analysis/anu2b/reprice.json.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from qnu import grid  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import antinu as AN  # noqa: E402
from qnu import ntbeam as NB  # noqa: E402
from qnu import twirl as TW  # noqa: E402
from qnu import twirl_opt as TO  # noqa: E402


t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)


modes = grid.modes(3, True)      # 11 modes, as anu2 M("11")
P = HM.Params(mu=0.3)            # as anu2
KEYS = ("sum", "T", "rot", "fix", "units_ii")
CASES = ((1, 1), (2, 1), (1, 2), (2, 2), (3, 1))


def nb_rows(tw, Wd):
    rows = {}
    for nn, nb in CASES:
        pieces, L, _ = AN.nb_point_pieces(tw, P, 0.1, nn, nb, "nt", Wd=Wd)
        C = TW.Circuit(L.k)
        for _, Pp in pieces:
            C.extend(Pp)
        c = TW.census(TW.merge_1q(C))
        rows[f"{nn}+{nb}"] = {x: c[x] for x in KEYS}
        log("nb", nn, nb, rows[f"{nn}+{nb}"])
    A = np.array([[nn + nb, nn * nb] for nn, nb in CASES], float)
    y = np.array([rows[f"{nn}+{nb}"]["sum"] for nn, nb in CASES], float)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return rows, {"per_register": float(sol[0]), "per_pair": float(sol[1]),
                  "resid": float(np.abs(A @ sol - y).max())}


def nn_rows(tw, Wd):
    rows = {}
    for N in (2, 3, 4):
        C, _, _ = TW.point_circuit(tw, P, 0.1, N, "nt", Wd=Wd)
        c = TW.census(TW.merge_1q(C))
        rows[str(N)] = {x: c[x] for x in KEYS}
        log("nn", tw.L, N, rows[str(N)])
    A = np.array([[N, N * (N - 1) / 2] for N in (2, 3, 4)], float)
    y = np.array([rows[str(N)]["sum"] for N in (2, 3, 4)], float)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return rows, {"per_register": float(sol[0]), "per_pair": float(sol[1]),
                  "resid": float(np.abs(A @ sol - y).max())}


out = {}
tw_x = AN.build_twirl_nb(modes, True)        # crossed label (exact for nu-nu and nu-nubar)
tw_n = TW.build_twirl(modes)                 # nu-nu label
out["L_crossed"], out["L_nunu"] = int(tw_x.L), int(tw_n.L)
for wname, mk in (("c6c", lambda tw: TO.preset_W(tw, "nt")), ("beam", NB.beam_W)):
    Wx = mk(tw_x)
    log("W built", wname, "crossed")
    Wn = mk(tw_n)
    log("W built", wname, "nunu")
    r = {}
    r["nb_crossed"] = nb_rows(tw_x, Wx)
    r["nn_crossed"] = nn_rows(tw_x, Wx)
    r["nn_nunu"] = nn_rows(tw_n, Wn)
    out[wname] = r
    log("fit", wname, {k: v[1] for k, v in r.items()})

# order-2 step model of ANU2: (2L-1) points.  mixed: N_nu = N_nubar = N/2 on the
# crossed label, with N_nu N_nubar crossed pairs and 2 C(N/2, 2) like-species pairs;
# pure nu: N on the nu-nu label.
steps = {}
for wname in ("c6c", "beam"):
    a_x, b_x = out[wname]["nb_crossed"][1]["per_register"], out[wname]["nb_crossed"][1]["per_pair"]
    a_n, b_n = out[wname]["nn_nunu"][1]["per_register"], out[wname]["nn_nunu"][1]["per_pair"]
    c_x = out[wname]["nn_crossed"][1]["per_pair"]   # like-species pairs (nu nu and nubar nubar)
    s = {}
    for N in (2, 4, 8, 32):
        h = N // 2
        mixed = (2 * out["L_crossed"] - 1) * (a_x * N + b_x * h * h + c_x * h * (h - 1))
        pure = (2 * out["L_nunu"] - 1) * (a_n * N + b_n * N * (N - 1) / 2)
        s[str(N)] = {"pure": pure, "mixed": mixed, "ratio": mixed / pure}
    steps[wname] = s
    log("steps", wname, s)
out["steps"] = steps
with open(os.path.join(HERE, "reprice.json"), "w") as f:
    json.dump(out, f, indent=1)
log("done")
