"""C9 cost tables (both metrics) from built circuits, plus the labelled
general-N estimate.  Run from the repo root:
    python3 analysis/c9/c9_costs.py > analysis/c9/c9_costs.out
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from qnu import antisym as A          # noqa: E402
from qnu import grid                  # noqa: E402
from qnu import resources as R        # noqa: E402
from qnu.qutrit_sim import Circuit    # noqa: E402


def fmt_row(r, part=None):
    d = r if part is None else r[part]
    nt, ft = d["native"], d["ft"]
    return (f"{nt['n2']:5d} {nt['n2_peephole']:5d} {nt['depth2']:5d} | "
            f"{ft['t_count']:5d} {ft['t_depth']:5d} {ft['n_other']:3d}")


print("# 1. sign step, built circuits (2 ancillas: sign qutrit + carry/chain scratch)")
print("#    near-term: n2 = SUM-type count, n2p = after SUM peephole, d2 = SUM depth")
print("#    FT: T = P9/T count, Td = T-depth, arb = non-Clifford+T gates (the |-> prep)")
rows = {}
for design in ("lex", "diff"):
    rows[design] = A.sign_step_costs([0, 1, 2, 3], design=design)
    print(f"\n## design = {design}")
    print("  n   L  qutrits |    n2   n2p    d2 |     T    Td arb")
    for r in rows[design]:
        print(f"{r['n']:3d} {r['L']:3d} {r['qutrits']:8d} | " + fmt_row(r))
    print("  parts:  comparator/chain        |  controlled swap")
    for r in rows[design]:
        print(f"{r['n']:3d} {r['L']:3d}   " + fmt_row(r, "comparator") + "  |  "
              + fmt_row(r, "cswap"))

for r in rows["lex"]:
    L = r["L"]
    assert r["native"]["n2"] == 27 * L + 1 and r["ft"]["t_count"] == 75 * L
    assert r["comparator"]["native"]["n2"] == 20 * L + 1 and r["comparator"]["ft"]["t_count"] == 60 * L
    assert r["cswap"]["native"]["n2"] == 7 * L and r["cswap"]["ft"]["t_count"] == 15 * L
for r in rows["diff"]:
    L = r["L"]
    assert r["native"]["n2"] == 17 * L - 3 and r["ft"]["t_count"] == 45 * L - 24
print("\nformulas (checked above, L = 1 + 2n):")
print("  lex : SUM 27L+1 (cmp 20L+1, cswap 7L);   T 75L (cmp 60L, cswap 15L)")
print("  diff: SUM 17L-3 (chain 10L-3, cswap 7L); T 45L-24 (chain 30L-24, cswap 15L)")

print("\n# 2. 'diff' orientation vs codebase s order: fraction of pairs with eps = -1")
for name, (zmax, flux) in {"11": (3, True), "28": (3, False), "35": (5, True)}.items():
    ml = grid.modes(zmax, flux)
    for key in ("s", "csy"):
        eps = A.order_sign_map(ml, key=key)
        print(f"  {name:>3} modes, key {key:3s}: {np.mean(eps < 0):.3f} of {eps.size} columns flipped")

print("\n# 3. C9b pieces on 11 modes (n = 2, L = 5)")
spec = A.RegSpec(2, 2)
q = spec.nq
k = 3 * q + 2
w1, w2 = list(range(q)), list(range(q, 2 * q))
for mode in ("native", "p9"):
    po = A.phase_oracle(spec, w1, w2, 2 * q, 2 * q + 1, k, key="csy", mode=mode)
    eq = A.equality_flag(w1, w2, 2 * q, list(range(2 * q + 1, 3 * q)), k)
    if mode == "native":
        print("  phase oracle near-term:", {x: R.nearterm_counts(po)[x] for x in ("n2", "depth2")})
        print("  equality flag near-term:", {x: R.nearterm_counts(eq)[x] for x in ("n2", "depth2")})
    else:
        f1, f2 = R.ft_counts(po), R.ft_counts(eq)
        print("  phase oracle FT:", {x: f1[x] for x in ("t_count", "t_depth", "n_zeta9", "n_other")},
              "(+ diag(1,-1,1): 39 T with a borrowed ancilla, GRWY Thm 22)")
        print("  equality flag FT:", {x: f2[x] for x in ("t_count", "t_depth", "n_zeta9", "n_other")})
print("  postselection success 1 - 1/M = 10/11; ancillas: oracle 1 + carry 1, flag 1 + tree L-1 = 4")

print("\n# 4. ESTIMATE (not built): general-N sorting-network antisymmetriser")
print("#    Berry et al. arXiv:1711.10460: seed of N keys (m trits, 3^m >= N^2: F|0>, Clifford),")
print("#    sort seed with S(N) comparators (record qutrit each), reject collisions (N-1 adjacent")
print("#    equality tests, P_success > 1/2), then per comparator in reverse: controlled swap of")
print("#    the system registers, diag(1,-1,1) on the record, comparator to erase the record.")
print("#    S(N) = odd-even mergesort (p^2-p+4) 2^(p-2) - 1, depth p(p+1)/2, N = 2^p.")
print("#    per seed comparator: 27m+1 SUM / 75m T; per system comparator: 27L+1 SUM / 75L T + 39 T.")


def eq_cost(m):
    kk = 3 * m + 2
    e = A.equality_flag(list(range(m)), list(range(m, 2 * m)), 2 * m,
                        list(range(2 * m + 1, 3 * m)), kk)
    return R.nearterm_counts(e)["n2"], R.ft_counts(e)["t_count"]


print("\n   N  S(N) depth  m |  L |  SUM (est)     T (est)  record+seed anc")
for L in (5, 7):
    for p in (1, 2, 3, 4, 5):
        N = 2 ** p
        S = (p * p - p + 4) * 2 ** (p - 2) - 1 if p >= 2 else 1
        dep = p * (p + 1) // 2
        m = max(1, math.ceil(2 * math.log(N, 3) - 1e-12))
        eS, eT = eq_cost(m)
        sum_ = S * ((27 * m + 1) + (27 * L + 1)) + (N - 1) * eS
        t_ = S * (75 * m + 75 * L + 39) + (N - 1) * eT
        print(f"{N:4d} {S:5d} {dep:5d} {m:2d} | {L:2d} | {sum_:9d} {t_:11d}  {S + N * m:6d}")
print("\n   N = 2 direct sign step (built): L=5: 136 SUM, 375 T + 1 arbitrary rotation;"
      " L=7: 190 SUM, 525 T + 1 rotation.")
