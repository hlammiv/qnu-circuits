"""C6h: count-register pair layer for the collective (A) step (opt-in).

The pair layer of one group of a twirl point (:func:`qnu.twirl._pair_layer`) is

    exp(-i ang sum_{i<j} phi_g(f_i, f_j))

on the N flag qutrits f_i in {0, 1, 2} (phi_g on levels {1, 2}, 0 if either flag
is 0).  ``pairs='pairwise'`` builds it from N(N-1)/2 two-qutrit diagonals.  The
sum is symmetric, so it depends only on two counts:

    m = #{i: f_i != 0},   d = sum_i bal(f_i) = n_1 - n_2   (bal: 0, 1, 2 -> 0, 1, -1),

    g = 0  (PHI[0], (QQ - sz sz)/4):  sum_{i<j} phi = n_1 n_2 / 2 = (m^2 - d^2) / 8,
    g = 1, 2 (-sx sx/4, -sy sy/4):    sum_{i<j} phi = (m - d^2) / 8,

where for g = 1, 2 the flags are already rotated into the group's basis by the
U frames, so d is the count in that basis.  The layer here:

* writes d (and for g = 0 also m) into balanced-ternary count registers by N
  single-trit increments (:func:`qnu.arith.ripple_adder` with a 1-trit addend;
  FT: :func:`qnu.ftmbu.adder_component`, exact Clifford+T carries with
  measurement-based uncompute).  Increment j (1-based) only touches the low
  w_j = count_width(j) trits: the partial count fits there, so no carry leaves
  them.  m adds q = f^2 (a temporary qutrit; C'(X) in FT, cleared by MBU at 0 T);
* applies exp(i (c2 v^2 + c1 v)) to each count register v = sum_a 3^a t_a
  (w single-trit phases and w(w-1)/2 two-trit diagonals, all 'rot:count');
* uncomputes the counts (the increments in reverse).
The linear part m/8 of g = 1, 2 is a one-body phase on every flag ('rot:onebody',
as in the pairwise layer; merge_1q absorbs it into the adjacent U frames).

Every phase lives on the count registers, so the layer is a function of the
counts for ANY rotation angles: synthesis error in those rotations cannot break
the permutation symmetry (unlike the pairwise layer, which needs identical
compiled gates on every pair).

Cost per group: 2N increments (4N for g = 0) of <= w = count_width(N) trits
(O(N log N) SUM / T) and O(w^2) rotations, against O(N^2) SUM and rotations
for the pairwise layer.  Wires: m (w), d (w), carries (w - 2), q, and one clean
FT ancilla for the cubic carry shifts: 3 w + 0 extra (``count_wires``).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from . import arith as ar
from . import arith_bcrs as bc
from . import ftmbu as FM
from . import qutrit_sim as qs
from .qutrit_sim import Circuit

__all__ = ["count_width", "CountWires", "count_wires", "n_count_wires", "count_layer",
           "count_phase", "layer_target_phase"]


def count_width(N: int) -> int:
    """Smallest w with (3^w - 1)/2 >= N (balanced range [-N, N])."""
    w = 1
    while (3 ** w - 1) // 2 < N:
        w += 1
    return w


@dataclass
class CountWires:
    """Wires of the count registers (LSB first)."""
    m: list
    d: list
    carry: list
    q: int
    wa: int

    @property
    def all(self) -> list:
        return list(self.m) + list(self.d) + list(self.carry) + [self.q, self.wa]


def n_count_wires(N: int) -> int:
    w = count_width(N)
    return 2 * w + max(w - 2, 0) + 2


def count_wires(N: int, start: int) -> CountWires:
    w = count_width(N)
    nc = max(w - 2, 0)
    r = list(range(start, start + n_count_wires(N)))
    return CountWires(r[:w], r[w:2 * w], r[2 * w:2 * w + nc], r[2 * w + nc], r[2 * w + nc + 1])


# ----------------------------------------------------------------------------
# increments (local circuits, cached, remapped)
# ----------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _incr_local(n: int, mode: str):
    """(A, A^dag, k_loc) of b += a on local wires a = 0, b = 1..n, carries n+1..2n-2,
    FT clean ancilla 2n-1 (max(n-2, 0) carries)."""
    nc = max(n - 2, 0)
    a_w, b_w = [0], list(range(1, n + 1))
    anc = list(range(n + 1, n + 1 + nc))
    wa = n + 1 + nc
    k = wa + 1
    if mode == "nt":
        add = ar.ripple_adder(n, 1, native=True, cell="half")
        wm = {add.a[0]: 0, **{add.b[i]: b_w[i] for i in range(n)},
              **{add.anc[i]: anc[i] for i in range(len(add.anc))}}
        A = _remap(add.circuit, wm, k)
        return A, A.inverse(), k
    if mode == "ft":
        A, Ad = FM.adder_component(n, 1, a_w, b_w, anc, wa, k, mbu=True)
        return A, Ad, k
    raise ValueError(mode)


def _remap(C: Circuit, wmap, k: int) -> Circuit:
    out = Circuit(k)
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("permutation ops cannot be remapped")
        out.ops.append(qs.Op("gate", U=op.U, targets=tuple(wmap[q] for q in op.targets),
                             controls=tuple(wmap[q] for q in op.controls),
                             control_values=tuple(op.control_values), label=op.label))
    return out


def _incr(a: int, reg: Sequence[int], cw: CountWires, n: int, mode: str, k: int,
          inverse: bool = False) -> Circuit:
    A, Ad, kl = _incr_local(n, mode)
    nc = max(n - 2, 0)
    wm = {0: a, **{1 + i: reg[i] for i in range(n)}, **{n + 1 + i: cw.carry[i] for i in range(nc)},
          n + 1 + nc: cw.wa}
    return _remap(Ad if inverse else A, wm, k)


def _square_into(f: int, q: int, mode: str, k: int) -> Circuit:
    """q += f^2 (q clean)."""
    if mode == "ft":
        return bc.cprime_x_p9(f, q, k)
    return ar.multiplexed_shift(lambda x: (x * x) % 3, [f], q, k, native=True, label="Tsq")


def _square_clear(f: int, q: int, mode: str, k: int) -> Circuit:
    """q -= f^2 (q = f^2 before, 0 after); FT by Fourier measurement (Clifford correction)."""
    if mode == "ft":
        return FM.mbu_clear(q, lambda mm: Circuit(k).gate(
            FM._wdiag(lambda v: -mm * v * v), [f], label="fix:mbu"), k)
    return _square_into(f, q, mode, k).inverse()


# ----------------------------------------------------------------------------
# phases on a count register
# ----------------------------------------------------------------------------
def _bal(x: int) -> int:
    return ar.bal(x)


def count_phase(reg: Sequence[int], c2: float, c1: float, k: int, label: str = "rot:count",
                tol: float = 1e-14) -> Circuit:
    """exp(i (c2 v^2 + c1 v)) on the balanced register v = sum_a 3^a bal(t_a)
    (global phase included)."""
    w = len(reg)
    one = {a: np.array([c2 * 9 ** a * _bal(t) ** 2 + c1 * 3 ** a * _bal(t) for t in range(3)])
           for a in range(w)}
    C = Circuit(k)
    for a in range(w):
        for b in range(a + 1, w):
            psi = np.array([[2 * c2 * 3 ** (a + b) * _bal(x) * _bal(y) for y in range(3)]
                            for x in range(3)])
            D = bc.diagonal_2q(psi, reg[a], reg[b], k)
            for op in D.ops:
                if op.label == "Ph_x":
                    one[a] = one[a] + np.angle(np.diag(op.U))
                elif op.label == "Ph_t":
                    one[b] = one[b] + np.angle(np.diag(op.U))
                else:
                    if len(op.targets) == 1:
                        op.label = label
                    C.ops.append(op)
    for a in range(w):
        th = one[a]
        if np.max(np.abs(np.angle(np.exp(1j * th)))) > tol:
            C.gate(qs.phase(th), [reg[a]], label=label)
    return C


# ----------------------------------------------------------------------------
# the layer
# ----------------------------------------------------------------------------
def _cycle(C: Circuit, fw, reg, cw: CountWires, c2: float, c1: float, mode: str, k: int,
           square: bool) -> None:
    N = len(fw)
    for j, f in enumerate(fw):
        n = count_width(j + 1)
        if square:
            C.extend(_square_into(f, cw.q, mode, k))
            C.extend(_incr(cw.q, reg, cw, n, mode, k))
            C.extend(_square_clear(f, cw.q, mode, k))
        else:
            C.extend(_incr(f, reg, cw, n, mode, k))
    C.extend(count_phase(reg[:count_width(N)], c2, c1, k))
    for j in reversed(range(N)):
        f = fw[j]
        n = count_width(j + 1)
        if square:
            C.extend(_square_into(f, cw.q, mode, k))
            C.extend(_incr(cw.q, reg, cw, n, mode, k, inverse=True))
            C.extend(_square_clear(f, cw.q, mode, k))
        else:
            C.extend(_incr(f, reg, cw, n, mode, k, inverse=True))


def count_layer(fw: Sequence[int], g: int, angle: float, k: int, cw: CountWires,
                mode: str = "nt") -> Circuit:
    """exp(-i angle sum_{i<j} phi_g(f_i, f_j)) on the flag wires ``fw`` through count
    registers (module docstring); same operator as :func:`qnu.twirl._pair_layer`."""
    fw = list(fw)
    C = Circuit(k)
    if len(fw) < 2:
        return C
    if g == 0:
        _cycle(C, fw, cw.m, cw, -angle / 8.0, 0.0, mode, k, square=True)
        _cycle(C, fw, cw.d, cw, +angle / 8.0, 0.0, mode, k, square=False)
        return C
    ob = np.array([0.0, -angle / 8.0, -angle / 8.0])
    for w in fw:
        C.gate(qs.phase(ob), [w], label="rot:onebody")
    _cycle(C, fw, cw.d, cw, +angle / 8.0, 0.0, mode, k, square=False)
    return C


def layer_target_phase(flags: np.ndarray, g: int, angle: float) -> np.ndarray:
    """Reference: -angle sum_{i<j} phi_g(f_i, f_j) for rows of flag levels (n, N)."""
    from .twirl import PHI
    ph = np.zeros((3, 3))
    ph[1:, 1:] = PHI[g]
    flags = np.asarray(flags)
    out = np.zeros(len(flags))
    N = flags.shape[1]
    for i in range(N):
        for j in range(i + 1, N):
            out += ph[flags[:, i], flags[:, j]]
    return -angle * out


# ----------------------------------------------------------------------------
# point pieces, assembly and (B) at dE_tol = 0 (opt-in wrappers; qnu.twirl and
# qnu.assembly are used unchanged)
# ----------------------------------------------------------------------------
def count_layout(L0, N: int) -> tuple:
    """(layout with the count wires appended after L0's wires, CountWires)."""
    import dataclasses
    cw = count_wires(N, L0.k)
    return dataclasses.replace(L0, k=L0.k + n_count_wires(N)), cw


def b0_T_layer(tw, L, sign: int = -1) -> Circuit:
    """(B) at dE_tol = 0: T_1^{sign} = diag(e^{2 pi i sign ell_p / L}) on every momentum
    register, ell = a . (Z, sqrt-coordinates) (not a product of single-trit phases):
    one diagonal walk per register (:func:`qnu.stateprep.diagonal_walk`, phase 0 on
    unphysical codes; fixed angles)."""
    from . import stateprep as SP
    nq = 2 * L.n
    phi = np.zeros((3,) * nq)
    for z, e in zip(tw.modes, tw.ell):
        phi[SP.z1_code(z, L.n)] = sign * 2 * np.pi * float(e) / tw.L_inner
    C = Circuit(L.k)
    for r in range(L.N):
        C.extend(SP.diagonal_walk(phi, L.mom(r), L.k, label="fix:T"))
    return C


def point_pieces(tw, params, dt: float, N: int, mode: str = "nt", *, Wd=None, layout=None,
                 cw: CountWires | None = None, pairs: str = "pairwise", frames: str = "nondiag"):
    """:func:`qnu.twirl.point_pieces` with two opt-in changes:
    ``pairs='count'``: the D1 / D2 / D3 pair layers by :func:`count_layer` on ``cw``
    (``layout`` must contain the count wires, e.g. from :func:`count_layout`);
    a twirl with dE_tol = 0 ((B) at dE_tol = 0): T^dag by :func:`b0_T_layer`
    (everything else, W, flags, U frames, pair layers, is the (A) circuit with this
    twirl's weight).  Returns (pieces, layout, WData)."""
    import dataclasses
    from . import twirl as TW
    b0 = tw.dE_tol is not None
    if b0 and tw.dE_tol != 0:
        raise ValueError("only dE_tol = 0 admits the collective step")
    twA = dataclasses.replace(tw, dE_tol=None) if b0 else tw
    pieces, L, Wd = TW.point_pieces(twA, params, dt, N, mode, Wd=Wd, layout=layout, frames=frames)
    out = []
    fw = [L.flag_wires(r)[1] for r in range(N)]
    ang = dt * 2.0 * params.mu * tw.weight
    for name, P in pieces:
        if pairs == "count" and name in ("D1", "D2", "D3"):
            if cw is None:
                raise ValueError("pairs='count' needs the count wires cw")
            P = count_layer(fw, {"D1": 0, "D2": 1, "D3": 2}[name], ang, L.k, cw, mode)
        elif b0 and name == "T^dag":
            P = b0_T_layer(tw, L, -1)
        out.append((name, P))
    return out, L, Wd


def point_bodies(tw, params, dt: float, N: int, mode: str, order: int, Wd, L, *,
                 cw=None, pairs="pairwise", frames="nondiag") -> dict:
    """:func:`qnu.assembly.point_bodies` (ordering 'kg') with :func:`point_pieces`."""
    from . import assembly as AY
    kw = dict(Wd=Wd, layout=L, cw=cw, pairs=pairs, frames=frames)
    if order == 1:
        pieces, _, _ = point_pieces(tw, params, dt, N, mode, **kw)
        return {"point": AY._cat(pieces)}
    tau = dt / 2
    pf, _, _ = point_pieces(tw, params, tau, N, mode, **kw)
    pm, _, _ = point_pieces(tw, params, -tau, N, mode, **kw)
    p2, _, _ = point_pieces(tw, params, 2 * tau, N, mode, **kw)
    f = dict(pf)
    b = [(name + "^-1", P.inverse()) for name, P in reversed(pm)]
    bd = dict(b)
    mid = [("W^dag", f["W^dag"]), ("flags", f["flags"]), ("D1", f["D1"]),
           ("U2^dag", f["U2^dag"]), ("D2", f["D2"]), ("U3^dag U2", f["U3^dag U2"]),
           ("D3(dt)", dict(p2)["D3"]),
           ("U2^dag U3", bd["U3^dag U2^-1"]), ("D2'", bd["D2^-1"]), ("U2", bd["U2^dag^-1"]),
           ("D1'", bd["D1^-1"]), ("flags^dag", f["flags^dag"]), ("W", f["W"])]
    return {"fwd": AY._cat(pf), "mid": AY._cat(mid), "bwd": AY._cat(b)}


def build_assembly(modes, params, N: int, dt: float, *, order: int = 1, mode: str = "nt",
                   tw=None, Wd=None, pairs: str = "pairwise", fuse: bool = False,
                   flavor_gate=None):
    """:func:`qnu.assembly.build_assembly` (ordering 'kg', walk kinetic) with the
    opt-in pair layers / (B)-at-0 twirl of :func:`point_pieces`.  With
    ``pairs='count'`` the layout carries the count wires (``asm.info['cw']``); the
    product-support simulator does not apply then (use a sparse run)."""
    from . import assembly as AY, antisym as AS, kinetic as KN, grid, twirl as TW
    tw = TW.build_twirl(modes) if tw is None else tw
    Wd = TW.build_W(tw, mode) if Wd is None else Wd
    n = grid.n_trits_needed(tw.modes)
    L = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    cw = None
    if pairs == "count":
        L, cw = count_layout(L, N)
    spec = AS.RegSpec(n, 2)
    walk = KN.find_walk(tw.modes, n)
    prep = AY.prep_circuit(spec, L, mode, flavor_gate=flavor_gate)
    fin, fout = AY.frame_circuits(tw, params, L)
    kin_full = AY._kin(tw, params, dt, L, "walk", walk)
    kin_half = AY._kin(tw, params, dt / 2, L, "walk", walk) if order == 2 else None
    bodies = point_bodies(tw, params, dt, N, mode, order, Wd, L, cw=cw, pairs=pairs)
    if fuse:
        from . import twirl_opt as TO
        bodies = {name: TO.fuse_sums(B) for name, B in bodies.items()}
    return AY.Assembly(tw=tw, params=params, N=N, mode=mode, order=order, dt=dt, layout=L, Wd=Wd,
                       spec=spec, prep=prep, frame_in=fin, frame_out=fout, kin_full=kin_full,
                       kin_half=kin_half, bodies=bodies, kinetic_design="walk",
                       info={"points_per_step": tw.L if order == 1 else 2 * tw.L - 1,
                             "fuse": fuse, "frames": "nondiag", "sink": False, "cw": cw,
                             "pairs": pairs}, ordering="kg")


def run_sparse(asm, n_steps: int, rows0, *, extra_clean=()) -> dict:
    """Gate-level sparse run (:func:`qnu.stateprep.sim_sparse`) of the assembled
    circuit from prep inputs ``rows0``; product-space states after every step and the
    leak (weight on unphysical codes or dirty ancillas, count wires included)."""
    from . import stateprep as SP, twirl as TW
    L = asm.layout
    cwires = list(asm.info["cw"].all) if asm.info.get("cw") is not None else []
    cwires += list(extra_clean)
    n_sp = 3 * asm.tw.M
    dim = n_sp ** L.N
    B = len(rows0)

    def readout(rows, amps, tags):
        idx = TW.decode_rows(asm.tw, L, rows)
        if cwires:
            idx = np.where(np.any(rows[:, cwires], axis=1), -1, idx)
        bad = idx < 0
        lk = np.zeros(B)
        np.add.at(lk, tags[bad], np.abs(amps[bad]) ** 2)
        out = np.zeros((dim, B), dtype=complex)
        np.add.at(out, (idx[~bad], tags[~bad]), amps[~bad])
        return out, lk

    r, a, t = SP.sim_sparse(asm.prep, rows0, np.ones(B), np.arange(B))
    r, a, t = SP.sim_sparse(asm.frame_in, r, a, t)
    body = asm.body()
    tail = asm.tail()
    res = {"states": {}, "leak": {}}
    for j in range(1, n_steps + 1):
        K = asm.kin_full if (asm.order == 1 or j > 1) else asm.kin_half
        r, a, t = SP.sim_sparse(K, r, a, t)
        r, a, t = SP.sim_sparse(body, r, a, t)
        rr, aa, tt = SP.sim_sparse(tail, r, a, t)
        res["states"][j], res["leak"][j] = readout(rr, aa, tt)
    return res
