"""C2 cost tables: one-neutrino kinetic step, every design, both metrics.

Run from the repo root (memory cap as in README):
    python3 analysis/c2/c2_counts.py > analysis/c2/c2_counts.out

Every counted circuit is first verified against evolution.U_kin_1 (exact, no
phase fitting): dense for the ancilla-free designs, sparse column-by-column
for 'flags' (all inputs on 11 and 28 modes; every 5th input on 35 modes, all
105 in tests/test_kinetic.py::test_flags_35_modes, marked slow).
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from qnu import embedding as EM  # noqa: E402
from qnu import evolution as EV  # noqa: E402
from qnu import grid  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import kinetic as KN  # noqa: E402
from qnu import resources as R  # noqa: E402

T_CHECK = 1.7
PARAMS = {"pdg": HM.Params(), "csy": HM.Params.csy(10.0)}
GRIDS = [("11", 3, True), ("28", 3, False), ("35", 5, True)]


def verify(ms, n, design, p):
    W = 1 + 2 * n
    if design == "flags":
        k = W + KN.flags_ancillas(n)
        C = KN.kinetic_step(ms, p, T_CHECK, n, design=design, k=k)
        inputs = range(0, 3 * len(ms), 5) if len(ms) > 30 else None
        r = KN.verify_sparse(C, ms, EV.U_kin_1(ms, p, T_CHECK), n, k, inputs=inputs)
        return r["max_err"], r["leak"], r["n_inputs"]
    C = KN.kinetic_step(ms, p, T_CHECK, n, design=design)
    V = EM.isometry_one(ms, n)
    d = EM.compare_on_physical(C, EV.U_kin_1(ms, p, T_CHECK), V, n_random_states=6,
                               include_basis_states=range(3 * len(ms)), return_details=True)
    return d["max_err"], d["max_leakage"] ** 2, 3 * len(ms)


def main():
    t0 = time.time()
    print("# C2 one-neutrino kinetic step: counts (D = mass-basis diagonal; PMNS separate)")
    print(f"# verification time t = {T_CHECK}; errors are max |C - V U_kin_1| on physical inputs\n")

    # PMNS
    for name, p in PARAMS.items():
        Cp = KN.pmns_circuit(p).extend(KN.pmns_circuit(p, dagger=True))
        print(f"PMNS U and U^dag ({name}): {len(Cp.ops)} Givens rotations, "
              f"ft n_other = {R.ft_counts(Cp)['n_other']} (fixed, t-independent), 0 SUM")
    ms11 = grid.modes(3, True)
    p = PARAMS["pdg"]
    U1 = sp.kron(sp.csr_matrix(p.U), sp.identity(len(ms11)), format="csr")
    U2 = sp.kron(U1, U1, format="csr")
    H = HM.H_nunu(ms11, p)
    print(f"mass basis: max |[U(x)U, H_nunu]| on 11-mode N=2 = {abs(U2 @ H - H @ U2).max():.1e}\n")

    hdr = ("grid  M  n  W  K  phases(pdg/csy) | design   | SUM  depth2  n1  anc | "
           "T     Td   rot(pdg) rot(csy) | verify err (pdg/csy), leak, inputs")
    print(hdr)
    print("-" * len(hdr))
    for gname, zm, fl in GRIDS:
        ms = grid.modes(zm, fl)
        n = grid.n_trits_needed(ms)
        W = 1 + 2 * n
        K = len(KN.energy_classes(ms))
        nph = "/".join(str(KN.distinct_phase_count(ms, q)) for q in PARAMS.values())
        for design in KN.DESIGNS:
            k = W + KN.flags_ancillas(n) if design == "flags" else None
            Ds = {nm: KN.kinetic_diag(ms, q, T_CHECK, n, design=design, k=k)
                  for nm, q in PARAMS.items()}
            nt = R.nearterm_counts(Ds["pdg"])
            ft = {nm: R.ft_counts(D) for nm, D in Ds.items()}
            anc = KN.flags_ancillas(n) if design == "flags" else 0
            errs, leak, nin = [], 0.0, 0
            for nm, q in PARAMS.items():
                e, lk, nin = verify(ms, n, design, q)
                errs.append(e)
                leak = max(leak, lk)
            print(f"{gname:>4} {len(ms):>2} {n:>2} {W:>2} {K:>2}  {nph:>8}        | "
                  f"{design:<8} | {nt['n2']:>4} {nt['depth2']:>6} {nt['n1']:>4} {anc:>3} | "
                  f"{ft['pdg']['t_count']:>5} {ft['pdg']['t_depth']:>4} "
                  f"{ft['pdg']['n_approx']:>8} {ft['csy']['n_approx']:>8} | "
                  f"{errs[0]:.1e}/{errs[1]:.1e}, {leak:.0e}, {nin}", flush=True)
            if design == "flags" and ft["csy"]["t_count"] != ft["pdg"]["t_count"]:
                print(f"{'':>40}| (csy: T = {ft['csy']['t_count']}, "
                      f"SUM = {R.nearterm_counts(Ds['csy'])['n2']})")
        w = KN.find_walk(ms, n)
        print(f"{'':>40}| walk: {w.n_sum} SUM, {w.n_lines} lines on pivots "
              f"{[x[0] for x in w.walks]}; lower bound {KN.walk_lower_bound(len(ms), n)}; "
              f"identity bound (3^W-3)/2 = {(3 ** W - 3) // 2}")
        # C2a: |z| phase alone (flavor blind), z rows only
        Xz = KN.physical_levels(ms, n)[: len(ms), 1:]
        wz = KN.walk_for_rows(Xz)
        print(f"{'':>40}| C2a |z| phase alone: walk {wz.n_sum} SUM "
              f"(bound {KN.rows_lower_bound(len(ms), 2 * n)}), identity <= {(3 ** (2 * n) - 3) // 2}")
    # C2a.1: one trit per component (|z| <= sqrt2, 8 modes)
    ms8 = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x, y) != (0, 0)]
    w8 = KN.find_walk(ms8, 1)
    print(f"\nC2a.1 toy grid (n = 1, 8 modes, |z| in {{1, sqrt2}}): walk {w8.n_sum} SUM "
          f"(bound {KN.walk_lower_bound(8, 1)}), identity {(27 - 3) // 2}; "
          f"verify err {verify(ms8, 1, 'walk', PARAMS['pdg'])[0]:.1e}")
    Xz8 = KN.physical_levels(ms8, 1)[:8, 1:]
    print(f"C2a.1 |z| phase alone (2 qutrits): walk {KN.walk_for_rows(Xz8).n_sum} SUM "
          f"(bound {KN.rows_lower_bound(8, 2)})")
    print(f"\n# done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
