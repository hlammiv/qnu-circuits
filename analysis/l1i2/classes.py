"""L1i2 step 1: the distinct leak-visible vectors over all 10! pair orders, N = 5.

c(w) = Rint (12 phi(w) - 12 phibar) (exact integers, 119 rows; Rint, phi as in
../l1i/leakfeat.py and ../l1i/lattice.py).  A cycle w_1..w_K cancels the dt^3
leak iff sum_k c(w_k) = 0.  Writes classes.npz: the distinct vectors C (int64),
one representative order per vector, its multiplicity, and the S_5 action on
the classes (perm[g, i] = class of g . rep_i).

  PYTHONPATH=analysis/l1i python3 analysis/l1i2/classes.py
"""
import itertools
import os
import time

import numpy as np

import leakfeat as LF

HERE = os.path.dirname(os.path.abspath(__file__))
L1I = os.path.join(HERE, "..", "l1i")
N = 5
fe = LF.Features(N)
M = len(fe.pairs)
vis = np.load(os.path.join(L1I, f"visible_N{N}.npz"))
Rint = vis["Rint"].astype(np.int64)
phib12 = (12 * fe.phibar).round().astype(np.int64)
RintF = Rint.T.astype(float)       # exact in float64 (small integers)
rng = np.random.default_rng(7)
hv = rng.integers(-2 ** 62, 2 ** 62, size=Rint.shape[0], dtype=np.int64)
# hash(c) = hv . c mod 2^64 = phi . g + const, g = 12 Rint^T hv (mod 2^64)
with np.errstate(over="ignore"):
    g64 = 12 * (Rint * hv[:, None]).sum(axis=0)
    h0 = -(phib12 @ Rint.T * hv).sum()


def exact_c(pos):
    c = (12 * fe.phi_pos(pos) - phib12) @ RintF
    return np.rint(c).astype(np.int64)


def hash_pos(pos):               # = hsh(exact_c(pos)) without the 119-dim product
    with np.errstate(over="ignore"):
        return (fe.phi_pos(pos).astype(np.int64) * g64).sum(axis=-1) + h0


def hsh(C):                      # wraps mod 2^64, linear
    with np.errstate(over="ignore"):
        return (C * hv).sum(axis=-1)


t0 = time.time()
it = itertools.permutations(range(M))
hashes, reps, counts = {}, [], []
while True:
    blk = np.array(list(itertools.islice(it, 200000)), dtype=np.int8)
    if len(blk) == 0:
        break
    pos = np.argsort(blk, axis=1)
    h = hash_pos(pos)
    u, first, cnt = np.unique(h, return_index=True, return_counts=True)
    for x, f, c in zip(u.tolist(), first.tolist(), cnt.tolist()):
        k = hashes.get(x)
        if k is None:
            hashes[x] = len(reps); reps.append(blk[f]); counts.append(c)
        else:
            counts[k] += c
reps = np.array(reps, dtype=np.int8)
counts = np.array(counts)
pos = np.argsort(reps, axis=1)
C = exact_c(pos)
assert (hsh(C) == np.array(list(hashes))).all()
assert len(np.unique(C, axis=0)) == len(C), "hash collision"
print(f"{len(C)} distinct visible vectors over {counts.sum()} orders ({time.time() - t0:.0f} s)")
# S_5 action on classes
perms = list(itertools.permutations(range(N)))
act = np.empty((len(perms), len(C)), dtype=np.int32)
for gi, g in enumerate(perms):
    ridx = fe.relabel_index(g)
    o2 = ridx[reps.astype(int)]          # relabeled orders
    h = hash_pos(np.argsort(o2, axis=1))
    act[gi] = [hashes[x] for x in h.tolist()]
orb = np.full(len(C), -1)
norb = 0
for i in range(len(C)):
    if orb[i] < 0:
        orb[act[:, i]] = norb; norb += 1
print(f"{norb} S_5 orbits of classes; orbit sizes {np.bincount(np.bincount(orb))[1:].nonzero()[0] + 1}")
np.savez_compressed(os.path.join(HERE, "classes.npz"), C=C, reps=reps, counts=counts,
                    perms=np.array(perms), act=act, orb=orb)
