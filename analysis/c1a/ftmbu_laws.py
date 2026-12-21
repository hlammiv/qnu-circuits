"""C1a / L1c2: T-count laws of the qnu.ftmbu ripple adder for general n.

The notes quote 48n-96 T (exact carries) and 24n-42 T (MBU of the carry
ancillas) for the forward adder A (n-trit b += n_a-trit a, n-2 carry
ancillas + 1 clean work qutrit), and 72n-144 T for the C1 exact Clifford+T
adder.  tests/test_ftmbu.py asserts n = 3 only; this script builds n = 3..7
(n_a = n, the mod-3^n adder, and n_a = 2, the pair-term addend), counts T on
the executed branch of both measurement outcomes, and checks every circuit
against our ripple adder on sampled basis inputs (sparse exact simulation).
T_Adag is the inverse built without clean Z pad trits (no pad MBU), so it is
not the pair-term A^dag of adder_pair.

Run from the repo root:  python3 analysis/c1a/ftmbu_laws.py
Output: analysis/c1a/ftmbu_laws.json (and a table on stdout -> ftmbu_laws.out).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from qnu import arith as ar            # noqa: E402
from qnu import arith_bcrs as bc       # noqa: E402
from qnu import ftmbu as FM            # noqa: E402
from qnu import stateprep as SP        # noqa: E402
from qnu import twirl as TW            # noqa: E402

NS = range(3, 8)
N_SAMPLE = 200


def outs(C, ins):
    ins = np.array(ins, dtype=np.int8)
    r, a, t = SP.sim_sparse(C, ins, np.ones(len(ins)), np.arange(len(ins)))
    res = []
    for j in range(len(ins)):
        d = {}
        for row, amp in zip(map(tuple, r[t == j]), a[t == j]):
            d[row] = d.get(row, 0) + amp
        res.append({kk: v for kk, v in d.items() if abs(v) > 1e-12})
    return res


def T(C, m):
    return TW.census(FM.realize(C, m))["T"]


def one(n, n_a, rng):
    nc = max(n - 2, 0)
    a_w, b_w = list(range(n_a)), list(range(n_a, n_a + n))
    anc_w = list(range(n_a + n, n_a + n + nc))
    w = n_a + n + nc
    k = w + 1
    ref = ar.ripple_adder(n, n_a, cell="half")
    R = SP.remap(ref.circuit, {q: q for q in range(w)}, k)
    ins = [tuple(rng.integers(0, 3, n_a + n)) + (0,) * (nc + 1) for _ in range(N_SAMPLE)]
    ref_out = outs(R, ins)
    row = dict(n=n, n_a=n_a, qutrits=k, ancillas=nc + 1)
    for mbu in (False, True):
        A, Ad = FM.adder_component(n, n_a, a_w, b_w, anc_w, w, k, mbu=mbu)
        O = outs(A, ins)
        err = 0.0
        for o, r_ in zip(O, ref_out):
            assert list(o) == list(r_), (n, n_a, mbu)
            err = max(err, abs(list(o.values())[0] - 1))
        t1, t2 = T(A, 1), T(A, 2)
        assert t1 == t2
        row["mbu" if mbu else "exact"] = dict(T_A=t1, T_Adag=T(Ad, 1), max_amp_err=err,
                                              n_inputs=len(ins))
    if n_a == n:
        row["C1_exact_T"] = TW.census(bc.ours_ripple_adder_exact_ft(n).circuit)["T"]
    return row


def main():
    rng = np.random.default_rng(20261221)
    rows = []
    for n in NS:
        for n_a in sorted({n, 2}):
            rows.append(one(n, n_a, rng))
    laws = {}
    for n_a_rule in ("n", "2"):
        rs = [r for r in rows if (r["n_a"] == r["n"]) == (n_a_rule == "n")]
        laws[n_a_rule] = dict(
            exact_48n_96=all(r["exact"]["T_A"] == 48 * r["n"] - 96 for r in rs),
            mbu_24n_42=all(r["mbu"]["T_A"] == 24 * r["n"] - 42 for r in rs),
            ancillas_n_1=all(r["ancillas"] == r["n"] - 1 for r in rs))
    laws["C1_72n_144"] = all(r["C1_exact_T"] == 72 * r["n"] - 144 for r in rows if "C1_exact_T" in r)
    out = dict(rows=rows, laws_hold={"n_a=n": laws["n"], "n_a=2": laws["2"],
                                     "C1_72n_144 (n_a=n)": laws["C1_72n_144"]})
    with open(os.path.join(HERE, "ftmbu_laws.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("| n | n_a | anc | T exact (48n-96) | T MBU (24n-42) | T A^dag exact / MBU | C1 exact | max err |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['n']} | {r['n_a']} | {r['ancillas']} | {r['exact']['T_A']} ({48*r['n']-96}) | "
              f"{r['mbu']['T_A']} ({24*r['n']-42}) | {r['exact']['T_Adag']} / {r['mbu']['T_Adag']} | "
              f"{r.get('C1_exact_T', '-')} | {max(r['exact']['max_amp_err'], r['mbu']['max_amp_err']):.1e} |")
    print("\nlaws hold:", json.dumps(out["laws_hold"]))


if __name__ == "__main__":
    main()
