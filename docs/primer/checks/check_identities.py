"""Numerical check of every equation and circuit identity stated in primer.tex.

Run from the repository root:
    bash -c 'ulimit -v 2000000; OMP_NUM_THREADS=2 timeout 300 python3 docs/primer/checks/check_identities.py'
Conventions are those of qnu.qutrit_sim (qutrit 0 = top wire = most significant
Kronecker factor; SUM|a,b> = |a,a+b>; givens(j,k,theta,phi); phase([a0,a1,a2])).
"""
import os
import sys

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from qnu.qutrit_sim import (OMEGA, X_PLUS as X, X_MINUS, Z_CLOCK as Z, HADAMARD as F, SUM,
                            SUM_DAG, SWAP, X12, PI_SYM, level_swap, givens, phase,
                            exp_pi_sym, Circuit, circuit_unitary, random_unitary)
from qnu import grid
from qnu.hamiltonians import Params
from qnu.evolution import pair_term_target

I3 = np.eye(3)
dag = lambda A: A.conj().T
ket = lambda j, d=3: np.eye(d)[:, j]
proj = lambda j: np.outer(ket(j), ket(j))
rng = np.random.default_rng(2026)
results = []


def check(name, cond):
    results.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")


def two_count(c):
    return sum(len(op.targets) + len(op.controls) == 2 for op in c.ops)


# ---------------------------------------------------------------- diagram order
A, B = random_unitary(3, seed=1), random_unitary(3, seed=2)
check("circuit 'A then B' = B@A", np.allclose(circuit_unitary(Circuit(1).gate(A, [0]).gate(B, [0]), 1), B @ A))
check("top wire = leftmost Kronecker factor",
      np.allclose(circuit_unitary(Circuit(2).gate(A, [0]).gate(B, [1]), 2), np.kron(A, B)))
check("gate target list order: gate(U,[1,0]) = SWAP U SWAP",
      np.allclose(circuit_unitary(Circuit(2).gate(SUM, [1, 0]), 2), SWAP @ SUM @ SWAP))

# ---------------------------------------------------------------- single qutrit
check("X|j> = |j+1>", all(np.allclose(X @ ket(j), ket((j + 1) % 3)) for j in range(3)))
check("Z|j> = w^j|j>", all(np.allclose(Z @ ket(j), OMEGA ** j * ket(j)) for j in range(3)))
check("F|j> = sum_k w^{jk}|k>/sqrt3",
      all(np.allclose(F @ ket(j), sum(OMEGA ** (j * k) * ket(k) for k in range(3)) / np.sqrt(3)) for j in range(3)))
check("ZX = w XZ", np.allclose(Z @ X, OMEGA * X @ Z))
check("F X F^dag = Z", np.allclose(F @ X @ dag(F), Z))
check("F Z F^dag = X^dag", np.allclose(F @ Z @ dag(F), dag(X)))
check("X^dag = X_MINUS = X^2", np.allclose(dag(X), X_MINUS) and np.allclose(X @ X, X_MINUS))
check("F^2 = X12", np.allclose(F @ F, X12))
check("F^4 = 1", np.allclose(np.linalg.matrix_power(F, 4), I3))
check("X12 = |0><0| + |1><2| + |2><1|",
      np.allclose(X12, proj(0) + np.outer(ket(1), ket(2)) + np.outer(ket(2), ket(1))))
ok = True
for (j, k) in [(0, 1), (1, 2), (0, 2)]:
    for th, ph in rng.uniform(-np.pi, np.pi, size=(5, 2)):
        Hjk = np.exp(-1j * ph) * np.outer(ket(j), ket(k)) + np.exp(1j * ph) * np.outer(ket(k), ket(j))
        ok &= np.allclose(givens(j, k, th, ph), expm(-0.5j * th * Hjk))
        ok &= np.allclose(dag(givens(j, k, th, ph)), givens(j, k, -th, ph))
check("givens = exp[-i th/2 (e^{-i ph}|j><k| + h.c.)], R^dag = R(-th)", ok)
a = rng.uniform(-3, 3, 3)
check("Ph(a) = diag(e^{i a_j})", np.allclose(phase(a), np.diag(np.exp(1j * a))))
check("givens(1,2,pi) = Ph(0,-pi/2,-pi/2) X12 (not X12)",
      np.allclose(givens(1, 2, np.pi), phase([0, -np.pi / 2, -np.pi / 2]) @ X12)
      and not np.allclose(givens(1, 2, np.pi), X12))
X01 = level_swap(0, 1)
check("R^(02)(th,ph) = X01 R^(12)(th,ph) X01",
      all(np.allclose(givens(0, 2, th, ph), X01 @ givens(1, 2, th, ph) @ X01)
          for th, ph in rng.uniform(-3, 3, size=(5, 2))))


def zero_angles(u, v):
    """(theta, phi) of R^{(jk)} with R (u, v)_{jk} = (*, 0)."""
    th = 2 * np.arctan2(abs(v), abs(u))
    ph = np.angle(v) - np.angle(u) - np.pi / 2 if abs(u) > 1e-14 else np.angle(v) - np.pi / 2
    return th, ph


def givens_factor(U):
    """U = R12(t1) R01(t2) R12(t3) Ph(a), by Givens elimination of U's lower triangle."""
    M = U.copy()
    t3 = zero_angles(M[1, 0], M[2, 0]); M = givens(1, 2, *t3) @ M       # zero (2,0)
    t2 = zero_angles(M[0, 0], M[1, 0]); M = givens(0, 1, *t2) @ M       # zero (1,0)
    t1 = zero_angles(M[1, 1], M[2, 1]); M = givens(1, 2, *t1) @ M       # zero (2,1)
    assert np.allclose(M, np.diag(np.diag(M)))
    a = np.angle(np.diag(M))
    # M = G1 G2 G3 U  =>  U = G3^dag G2^dag G1^dag Ph(a), with R^dag(th,ph) = R(-th,ph)
    return [(t3[0], t3[1]), (t2[0], t2[1]), (t1[0], t1[1]), a]


ok = True
for s in range(20):
    U = random_unitary(3, seed=100 + s)
    (a1, p1), (a2, p2), (a3, p3), a = givens_factor(U)
    rec = givens(1, 2, -a1, p1) @ givens(0, 1, -a2, p2) @ givens(1, 2, -a3, p3) @ phase(a)
    ok &= np.allclose(rec, U)
check("U(3) = R12 R01 R12 Ph (Givens elimination, 20 Haar samples, 9 params)", ok)

# ---------------------------------------------------------------- two qutrits
check("SUM|a,b> = |a,a+b>", all(np.allclose(SUM @ np.kron(ket(a), ket(b)), np.kron(ket(a), ket((a + b) % 3)))
                                 for a in range(3) for b in range(3)))
check("SUM^3 = 1, SUM^dag = SUM^2", np.allclose(np.linalg.matrix_power(SUM, 3), np.eye(9))
      and np.allclose(SUM_DAG, SUM @ SUM))
CZ = np.diag([OMEGA ** (a * b) for a in range(3) for b in range(3)])
check("SUM = (1 x F^dag) CZ (1 x F)", np.allclose(np.kron(I3, dag(F)) @ CZ @ np.kron(I3, F), SUM))
check("CZ symmetric under wire exchange", np.allclose(SWAP @ CZ @ SWAP, CZ))
U = random_unitary(3, seed=5)
ok = True
for c in range(3):
    Cc = np.kron(proj(c), U) + np.kron(I3 - proj(c), I3)
    ok &= np.allclose(circuit_unitary(Circuit(2).controlled(U, [0], [c], [1]), 2), Cc)
check("C_c(U) = |c><c| x U + (1-|c><c|) x 1 equals Circuit.controlled", ok)
Us = [random_unitary(3, seed=10 + c) for c in range(3)]
mux = sum(np.kron(proj(c), Us[c]) for c in range(3))
cm = Circuit(2)
for c in range(3):
    cm.controlled(Us[c], [0], [c], [1])
check("multiplexor sum_c |c><c| x U_c = C_0(U_0) C_1(U_1) C_2(U_2)", np.allclose(circuit_unitary(cm, 2), mux))
alpha = 0.7
lhs = np.kron(proj(0), np.exp(1j * alpha) * U) + np.kron(I3 - proj(0), I3)
rhs = np.kron(phase([alpha, 0, 0]), I3) @ (np.kron(proj(0), U) + np.kron(I3 - proj(0), I3))
check("C_0(e^{ia}U) = (Ph(a,0,0) x 1) C_0(U)  [controlled global phase is relative]", np.allclose(lhs, rhs))
Ssym, Dg = random_unitary(3, seed=21), phase(rng.uniform(-3, 3, 3))
C = lambda M: np.kron(proj(0), M) + np.kron(I3 - proj(0), I3)
check("C_0(S D S^dag) = (1xS) C_0(D) (1xS^dag)  [only D needs the control]",
      np.allclose(C(Ssym @ Dg @ dag(Ssym)), np.kron(I3, Ssym) @ C(Dg) @ np.kron(I3, dag(Ssym))))

# ---------------------------------------------------------------- relative map V
V = Circuit(2).gate(SUM, [1, 0]).gate(SUM, [0, 1])
Vm = circuit_unitary(V, 2)
check("V = SUM_{0->1} SUM_{1->0} (matrix order)", np.allclose(Vm, SUM @ (SWAP @ SUM @ SWAP)))
check("V|x,y> = |x+y, x-y>", all(np.allclose(Vm @ np.kron(ket(x), ket(y)), np.kron(ket((x + y) % 3), ket((x - y) % 3)))
                                  for x in range(3) for y in range(3)))
check("state table: after step 1 |x+y,y>", all(
    np.allclose(circuit_unitary(Circuit(2).gate(SUM, [1, 0]), 2) @ np.kron(ket(x), ket(y)),
                np.kron(ket((x + y) % 3), ket(y))) for x in range(3) for y in range(3)))
check("V SWAP V^dag = 1 x X12", np.allclose(Vm @ SWAP @ dag(Vm), np.kron(I3, X12)))
check("V Pi_sym V^dag = 1 x (1+X12)/2", np.allclose(Vm @ PI_SYM @ dag(Vm), np.kron(I3, (I3 + X12) / 2)))
check("SWAP = V^dag (1 x X12) V", np.allclose(dag(Vm) @ np.kron(I3, X12) @ Vm, SWAP))
check("SWAP = (X12 x 1) SUM_{0->1} SUM^dag_{1->0} SUM_{0->1}",
      np.allclose(np.kron(X12, I3) @ SUM @ (SWAP @ SUM_DAG @ SWAP) @ SUM, SWAP))
check("two-qutrit gate count of V = 2", two_count(V) == 2)
# the same two-SUM trick fails on n=2-trit registers (mod 9 arithmetic)
bad = [(x, y) for x in range(9) for y in range(9) if (x + 2 * y) % 9 != (x - y) % 9]
check("on n=2 trits x+2y != x-y mod 9 for some inputs (V is a flavor-only trick)", len(bad) > 0)

# ---------------------------------------------------------------- flavor pair gate
ok = ok2 = ok3 = True
for th in rng.uniform(-4, 4, 8):
    G = phase([-th, -th / 2, -th / 2]) @ givens(1, 2, th, 0)
    ok &= np.allclose(G, expm(-0.5j * th * (I3 + X12)))
    ok2 &= np.allclose(dag(Vm) @ np.kron(I3, G) @ Vm, exp_pi_sym(th))
    ok3 &= np.allclose(exp_pi_sym(th), np.exp(-0.5j * th) * expm(-0.5j * th * SWAP))
    ok3 &= np.allclose(phase([-th, -th / 2, -th / 2]), np.exp(-0.5j * th) * phase([-th / 2, 0, 0]))
check("G(th) = exp(-i th (1+X12)/2) = Ph(-th,-th/2,-th/2) R12(th,0)", ok)
check("exp(-i th Pi_sym) = V^dag (1 x G) V", ok2)
check("exp(-i th Pi_sym) = e^{-i th/2} exp(-i th/2 SWAP); Ph split", ok3)
P = (I3 + X12) / 2
plus, minus = (ket(1) + ket(2)) / np.sqrt(2), (ket(1) - ket(2)) / np.sqrt(2)
check("(1+X12)/2: |0>,|+> eigenvalue 1, |-> eigenvalue 0",
      np.allclose(P @ ket(0), ket(0)) and np.allclose(P @ plus, plus) and np.allclose(P @ minus, 0))
ev = np.sort(np.linalg.eigvalsh(PI_SYM))
check("Pi_sym spectrum: 3 x 0 (antisym), 6 x 1 (sym)", np.allclose(ev, [0] * 3 + [1] * 6))
lam8 = [np.array(m, dtype=complex) for m in (
    [[0, 1, 0], [1, 0, 0], [0, 0, 0]], [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
    [[0, 0, 1], [0, 0, 0], [1, 0, 0]], [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
    [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], np.diag([1, 1, -2]) / np.sqrt(3))]
LL = sum(np.kron(m, m) for m in lam8)
check("Gell-Mann lambda.lambda = 2 SWAP - 2/3", np.allclose(LL, 2 * SWAP - 2 / 3 * np.eye(9)))
Jt = 0.29
Ut = expm(-1j * Jt * LL)
ratio = exp_pi_sym(4 * Jt) @ dag(Ut)
check("exp(-iJt lambda.lambda) = exp(-i th Pi_sym) up to a global phase at th = 4Jt",
      np.allclose(ratio, ratio[0, 0] * np.eye(9)))
UFc = Circuit(2).extend(V).gate(phase([0, 0, 0]), [1]).extend(V.inverse())
check("two-qutrit gate count of U_F = 4", two_count(UFc) == 4)

# ---------------------------------------------------------------- E3 identity (one-qutrit relative register)
f = rng.normal(size=3) + 1j * rng.normal(size=3)
lam = np.vdot(f, f).real
fh = f / np.sqrt(lam)
Wm = np.linalg.qr(np.column_stack([fh, rng.normal(size=(3, 2))]))[0]
Wm = Wm * (fh[0] / Wm[0, 0])  # first column exactly fh
t = 0.41
th = lam * t
G = phase([-th, -th / 2, -th / 2]) @ givens(1, 2, th)
cu = (Circuit(3).gate(dag(Wm), [0]).gate(SUM, [2, 1]).gate(SUM, [1, 2])
      .controlled(G, [0], [0], [2]).gate(SUM_DAG, [1, 2]).gate(SUM_DAG, [2, 1]).gate(Wm, [0]))
target = expm(-1j * lam * t * np.kron(np.outer(fh, fh.conj()), PI_SYM))
check("W C_0(U_F(lam t)) W^dag = exp(-i lam t |f><f| x Pi_sym) (27x27)", np.allclose(circuit_unitary(cu, 3), target))

# ---------------------------------------------------------------- balanced ternary
check("bt_encode(7,3) = [1,-1,1], levels [1,2,1]", grid.bt_encode(7, 3) == [1, -1, 1] and grid.encode_levels(7, 3) == [1, 2, 1])
check("7 = 1 - 3 + 9", 1 * 1 + (-1) * 3 + 1 * 9 == 7)
check("trit->level: -1->2, 0->0, +1->1", [grid.trit_to_level(t) for t in (-1, 0, 1)] == [2, 0, 1])
check("range of n trits = (3^n-1)/2 (n=1,2,3: 1,4,13)", [grid.bt_range(n) for n in (1, 2, 3)] == [1, 4, 13])
neg = Circuit(3).gate(X12, [0]).gate(X12, [1]).gate(X12, [2])
ok = True
for z in range(-13, 14):
    lv = grid.encode_levels(z, 3)
    out = neg.apply(np.eye(27)[:, grid.levels_to_index(lv)])
    ok &= grid.decode_levels(grid.index_to_levels(int(np.argmax(abs(out))), 3)) == -z
check("X12 on every trit negates all z in [-13,13] (n=3)", ok)
check("one-neutrino register layout [flavor, zx (LSB first), zy (LSB first)]",
      grid.register_levels(1, (7, -2), 3) == [1, 1, 2, 1, 1, 2, 0])
check("one-trit modular add = SUM (level = digit mod 3)", all(
    np.argmax(SUM @ np.kron(ket(grid.trit_to_level(a)), ket(grid.trit_to_level(b)))) % 3
    == grid.trit_to_level(((a + b + 1) % 3) - 1) for a in (-1, 0, 1) for b in (-1, 0, 1)))

# ---------------------------------------------------------------- next leaves
# C0b: phases of a, b, a+b, b-a span all nine phi_ab
feats = []
for which in ("a", "b", "a+b", "b-a"):
    for v in range(3):
        feats.append([1.0 if {"a": a, "b": b, "a+b": (a + b) % 3, "b-a": (b - a) % 3}[which] == v else 0.0
                      for a in range(3) for b in range(3)])
check("C0b: indicator functions of a, b, a+b, b-a span all 9 phi_ab (rank 9)", np.linalg.matrix_rank(np.array(feats)) == 9)
beta = rng.uniform(-3, 3, 3)
d1 = np.diag(dag(SUM) @ np.kron(I3, phase(beta)) @ SUM)
check("SUM^dag (1 x Ph(beta)) SUM = diag(e^{i beta_{a+b}})",
      np.allclose(d1, [np.exp(1j * beta[(a + b) % 3]) for a in range(3) for b in range(3)])
      and np.allclose(dag(SUM) @ np.kron(I3, phase(beta)) @ SUM, np.diag(d1)))
d2 = SUM @ np.kron(I3, phase(beta)) @ SUM_DAG
check("SUM (1 x Ph(beta)) SUM^dag = diag(e^{i beta_{b-a}})",
      np.allclose(d2, np.diag([np.exp(1j * beta[(b - a) % 3]) for a in range(3) for b in range(3)])))
phi = rng.uniform(-3, 3, 9)
coef = np.linalg.lstsq(np.array(feats).T, phi, rcond=None)[0]
check("C0b: random 9 phases solved exactly by the 12 single-qutrit phases", np.allclose(np.array(feats).T @ coef, phi))
ths = rng.uniform(-3, 3, 3)
mux = sum(np.kron(proj(c), givens(0, 1, ths[c])) for c in range(3))
cm = Circuit(2)
for c in range(3):
    cm.controlled(givens(0, 1, ths[c]), [0], [c], [1])
check("C5.2 uniformly controlled R^(01): sum_c |c><c| x R(th_c)", np.allclose(circuit_unitary(cm, 2), mux))

# ---------------------------------------------------------------- the physics context
modes = grid.modes(3, flux=True)
M = len(modes)
check("11-mode flux grid", M == 11)
pars = Params(mu=0.05)
t = 1.3
Zs = sorted({(p[0] + q[0], p[1] + q[1]) for p in modes for q in modes if p != q})
ok = True
nchk = 0
for Zb in Zs[:: max(1, len(Zs) // 6)]:
    Ut, info = pair_term_target(modes, pars, t, Zb)
    if info["lam"] == 0:
        continue
    v = np.zeros((M, M), dtype=complex)
    for (m1, m2, fv) in zip(info["m1"], info["m2"], info["fhat"]):
        v[m1, m2] = fv
    Pf = np.einsum("ij,kl->ijkl", v, v.conj())                 # (m1,m2 ; m1',m2')
    Pi = PI_SYM.reshape(3, 3, 3, 3)                             # (a1,a2 ; a1',a2')
    Op = np.einsum("ikjl,acbd->aickbjdl", Pf, Pi).reshape(9 * M * M, 9 * M * M)
    phi_ = 2 * pars.mu * info["lam"] * t
    Uf = np.eye(9 * M * M) + (np.exp(-1j * phi_) - 1) * Op
    ok &= np.allclose(Ut.toarray(), Uf)
    nchk += 1
check(f"pair term = 1 + (e^(-2i mu lam_Z t) - 1)|Z,fhat><Z,fhat| x Pi_sym ({nchk} Z blocks, 11 modes)", ok and nchk > 0)

print()
nf = sum(not r for _, r in results)
print(f"{len(results) - nf}/{len(results)} checks passed")
sys.exit(1 if nf else 0)
