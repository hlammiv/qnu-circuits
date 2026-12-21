"""C7a supplement: (1) is a sliding energy window a valid first-order term?
(2) what kind of partners survive exact kinetic-energy conservation?

(1) Within a Z block the bare first-order term is G = conj(f) f^T (rank one,
PSD).  A sliding window keeps G[D', D] iff |E_D' - E_D| <= dE: G_win = G o W
(Hadamard product).  The gap-based partition of qnu.weights is block diagonal
in classes, hence PSD.  The window is not a partition; we store the smallest
eigenvalue of G_win over all blocks (relative to the largest lambda_Z of the
grid) on a dE scan, per grid.

(2) At dE_tol = 0 (exact shells) every non-forward partner (z1', z2') of a
pair state (z1, z2) (same Z, same |z1|+|z2|, {z1', z2'} != {z1, z2}) is
classified: 'y_reflection' ({z1', z2'} = {R_y z1, R_y z2}, R_y: z_y -> -z_y),
'x_reflection' (z_x -> -z_x), 'other_D4' (another element of the square's
symmetry group maps the pair onto the partner), 'accidental' (none).  The
average number per pair state reproduces partners_avg of census_<M>.csv at
dE_tol = 0 (asserted).

Run from the repo root:  python3 analysis/c7a/window_partners.py
Output: analysis/c7a/window_partners.json (table on stdout -> window_partners.out).
"""
import csv
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from qnu import grid as GR          # noqa: E402
from qnu import weights as W        # noqa: E402

GRIDS = {11: dict(zmax=3, flux=True), 28: dict(zmax=3, flux=False),
         35: dict(zmax=5, flux=True)}
DES = sorted(set(np.round(np.arange(0.05, 2.0001, 0.05), 2).tolist() + [0.3]))
NEG = -1e-10

D4 = [lambda x, y: (x, y), lambda x, y: (x, -y), lambda x, y: (-x, y), lambda x, y: (-x, -y),
      lambda x, y: (y, x), lambda x, y: (-y, x), lambda x, y: (y, -x), lambda x, y: (-y, -x)]
NAMES = {1: "y_reflection", 2: "x_reflection"}


def window_scan(blocks):
    lam_max = max(b.lam for b in blocks)
    rows = []
    for dE in DES:
        worst, n_bad = 0.0, 0
        for b in blocks:
            if b.null or b.size < 2:
                continue
            G = np.outer(b.fvals.conj(), b.fvals)
            Wm = (np.abs(b.energies[:, None] - b.energies[None, :]) <= dE + 1e-9).astype(float)
            ev = np.linalg.eigvalsh(G * Wm)[0] / lam_max
            worst = min(worst, ev)
            n_bad += ev < NEG
        rows.append(dict(dE=dE, min_eig_over_lammax=float(worst), n_blocks_negative=int(n_bad)))
    return rows


def kind_of(s, sp):
    (p, q), target = s, {tuple(sp[0]), tuple(sp[1])}
    for i, g in enumerate(D4[1:], start=1):
        if {g(*p), g(*q)} == target:
            return NAMES.get(i, "other_D4")
    return "accidental"


def partner_split(modes):
    cnt, cnt_w, n_states = Counter(), Counter(), 0
    for b in W.z_blocks(modes):
        a2 = np.abs(b.fvals) ** 2
        for i, s in enumerate(b.pairs):
            n_states += 1
            for j, sp in enumerate(b.pairs):
                if frozenset(sp) == frozenset(s) or abs(b.energies[j] - b.energies[i]) > W.EQ_TOL:
                    continue
                k = kind_of(s, sp)
                cnt[k] += 1
                if a2[i] * a2[j] > 1e-24:
                    cnt_w[k] += 1
    kinds = ("y_reflection", "x_reflection", "other_D4", "accidental")
    tot, tot_w = sum(cnt.values()), sum(cnt_w.values())
    return dict(n_states=n_states,
                per_state={k: cnt[k] / n_states for k in kinds},
                per_state_total=tot / n_states,
                frac={k: cnt[k] / tot if tot else 0.0 for k in kinds},
                per_state_nonzero_weight={k: cnt_w[k] / n_states for k in kinds},
                frac_nonzero_weight={k: cnt_w[k] / tot_w if tot_w else 0.0 for k in kinds})


def csv_partners0(M):
    with open(os.path.join(HERE, f"census_{M}.csv")) as fh:
        r0 = next(csv.DictReader(fh))
    assert float(r0["dE_tol"]) == 0.0
    return float(r0["partners_avg"])


def main():
    out = {}
    for M, kw in GRIDS.items():
        modes = GR.modes(**kw)
        assert len(modes) == M
        blocks = W.z_blocks(modes)
        sc = window_scan(blocks)
        ps = partner_split(modes)
        assert abs(ps["per_state_total"] - csv_partners0(M)) < 1e-5   # csv keeps 6 digits
        out[str(M)] = dict(window=sc, window_any_negative=any(r["n_blocks_negative"] for r in sc),
                           window_min=min(r["min_eig_over_lammax"] for r in sc),
                           window_first_negative_dE=next((r["dE"] for r in sc
                                                          if r["n_blocks_negative"]), None),
                           partners_dE0=ps)
    with open(os.path.join(HERE, "window_partners.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("## (1) sliding window: min eigenvalue of G o W over blocks / max lambda_Z\n")
    print("| grid | any negative | first negative dE | min over scan |")
    print("|---|---|---|---|")
    for M, d in out.items():
        print(f"| {M} | {d['window_any_negative']} | {d['window_first_negative_dE']} | "
              f"{d['window_min']:.3e} |")
    print("\n## (2) exact-shell (dE_tol = 0) non-forward partners per pair state\n")
    print("| grid | total | y refl | x refl | other D4 | accidental | y refl frac (nonzero weight) |")
    print("|---|---|---|---|---|---|---|")
    for M, d in out.items():
        p = d["partners_dE0"]
        ps = p["per_state"]
        print(f"| {M} | {p['per_state_total']:.4f} | {ps['y_reflection']:.4f} | {ps['x_reflection']:.4f} | "
              f"{ps['other_D4']:.4f} | {ps['accidental']:.4f} | {p['frac']['y_reflection']:.3f} "
              f"({p['frac_nonzero_weight']['y_reflection']:.3f}) |")


if __name__ == "__main__":
    main()
