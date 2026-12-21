"""C5c: one full pair term of the two-neutrino Trotter step (notes eq:pair-evolution).

    e^{-i H_nunu t} = A^dag W [1 + sum_B |Z, r_B><Z, r_B| (x) (U_F(2 mu lambda_B t) - 1)] W^dag A,

A = per-component balanced-ternary adder |z1>|z2> -> |z1>|Z> (qnu.arith or the
BCRS adder of qnu.arith_bcrs), W = the Z-controlled state preparation of
:mod:`qnu.stateprep`, and the middle factor a multiplexed, reference-controlled
flavor gate (C3).  B runs over the non-null Z blocks (treatment A) or the
non-null (Z, energy class) blocks (treatment B); in B the j-th class of a Z
uses its own unphysical reference r_j (:func:`qnu.stateprep.prep_terms`), so a
single W serves all classes, or (``layered=True``) every class index j gets
its own W with reference 0 (needed for the multiplexed tree, design (i)).

Register (11- and 28-mode grids, n = 2; 35 modes n = 3)::

    0          a1   flavor of neutrino 1
    1 .. 2n    z1   (zx trits LSB first, then zy)
    2n+1       a2   flavor of neutrino 2
    then       Zx   (n trits of z2x, then pad trits up to 3)
               Zy   (same)
    then       adder ancillas (one per component), then the ancilla pool.

The input |a1, z1>|a2, z2> sits on (a1, z1, a2, z2) with pads and ancillas
|0>.  After A the Z wires hold the Z code (balanced, or unsigned Z + 3^n - 1
per component for the BCRS adder without correction; W and the flavor stage
only need an injective code).

Flavor stages (``flavor=``)
---------------------------
* ``'c3_native'`` / ``'c3_ft'``: :func:`qnu.flavor.multiplexed_flavor_gate`
  (methods anc_native / anc_ft) on a PRUNED label: the smallest subset of the
  label wires (Z trits, plus the z1 trits in which the references differ) on
  which physical labels with different angles stay distinct.  Labels of null
  or unphysical Z, and z1 values other than the references, never reach the
  reference with a nonzero angle (see :mod:`qnu.stateprep`), so they are
  don't-cares; unspecified pruned labels get angle 0.
* ``'fit'``: V^dag B12 D B12 V with the reference flag y (zero-flag tree on
  the fixed reference trits), h = (y - v)^2 - (t + 1)^2 (2 iff reference and
  t != 2, two exact C'(X)), and D = exp(i phi(label, h)) a diagonal fitted
  with :func:`qnu.stateprep.fit_sparse_fourier` on the physical labels only
  (phi = -theta on h = 2, 0 on h = 0, 1).  Near-term oriented: one SUM-walk
  step and one arbitrary phase per Fourier line.

Verification (:func:`verify_pair_term`) runs every physical basis column
through the circuit with the batched sparse simulator
(:func:`qnu.stateprep.sim_sparse`) and compares with
:func:`qnu.evolution.U_pair_rank1` (exact, no phase fit), plus leakage.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import grid
from . import qutrit_sim as qs
from . import arith as ar
from . import arith_bcrs as bc
from . import flavor as fl
from . import evolution as EV
from . import hamiltonians as HM
from . import stateprep as SP
from .qutrit_sim import Circuit

__all__ = ["PairLayout", "make_layout", "adder_circuit", "zcode_fn", "phys_rows",
           "prune_label", "flavor_stage", "pair_term_circuit", "verify_pair_term",
           "PairTerm", "interleaved_middle", "wrap_balanced",
           "wrapped_z_trits"]

N_Z = 3   # trits per component of Z on the zmax <= 5 grids (|Z| <= 13)


@dataclass
class PairLayout:
    n: int
    a1: int
    z1: list
    a2: int
    Zx: list
    Zy: list
    add_anc: list
    pool: list
    k: int
    #: C10i (3D): the Z_z wires (empty in 2D)
    Zz: list = field(default_factory=list)

    @property
    def d(self) -> int:
        return 3 if self.Zz else 2

    @property
    def Zc(self) -> list:
        """Per-component Z wires [Zx, Zy(, Zz)]."""
        return [self.Zx, self.Zy] + ([self.Zz] if self.Zz else [])

    @property
    def Z(self) -> list:
        return self.Zx + self.Zy + self.Zz

    @property
    def z2(self) -> list:
        return self.Zx[:self.n] + self.Zy[:self.n] + self.Zz[:self.n]

    @property
    def pads(self) -> list:
        return self.Zx[self.n:] + self.Zy[self.n:] + self.Zz[self.n:]


def make_layout(n: int, n_pool: int = 12, nZ=None, d: int = 2) -> PairLayout:
    """``nZ`` (optional, C10g): per-component Z trits (nZx, nZy), each >= n
    (default N_Z for both; the wrapped Z label of :func:`zcode_fn`).
    ``d=3`` (C10i): three momentum components (z1 on 3n trits, Zx, Zy, Zz,
    three adder ancillas); d = 2 is the unchanged 2D layout."""
    if d == 3:
        return _make_layout3(n, n_pool, nZ)
    if d != 2:
        raise ValueError(d)
    nZx, nZy = (N_Z, N_Z) if nZ is None else (int(nZ[0]), int(nZ[1]))
    if min(nZx, nZy) < n:
        raise ValueError("Z trits must be >= n")
    a1 = 0
    z1 = list(range(1, 1 + 2 * n))
    a2 = 1 + 2 * n
    Zx = list(range(a2 + 1, a2 + 1 + nZx))
    Zy = list(range(Zx[-1] + 1, Zx[-1] + 1 + nZy))
    add_anc = [Zy[-1] + 1, Zy[-1] + 2]
    pool = list(range(add_anc[-1] + 1, add_anc[-1] + 1 + n_pool))
    return PairLayout(n, a1, z1, a2, Zx, Zy, add_anc, pool, pool[-1] + 1 if pool else add_anc[-1] + 1)


def _make_layout3(n: int, n_pool: int, nZ=None) -> PairLayout:
    """C10i: [a1, z1 (3n), a2, Zx, Zy, Zz, 3 adder ancillas, pool]."""
    nz = (N_Z,) * 3 if nZ is None else tuple(int(x) for x in nZ)
    if len(nz) != 3 or min(nz) < n:
        raise ValueError("3D layout: three Z widths, each >= n")
    a1 = 0
    z1 = list(range(1, 1 + 3 * n))
    a2 = 1 + 3 * n
    comps, w = [], a2 + 1
    for m in nz:
        comps.append(list(range(w, w + m)))
        w += m
    add_anc = [w, w + 1, w + 2]
    pool = list(range(w + 3, w + 3 + n_pool))
    return PairLayout(n, a1, z1, a2, comps[0], comps[1], add_anc, pool,
                      pool[-1] + 1 if pool else add_anc[-1] + 1, Zz=comps[2])


def wrap_balanced(v: int, m: int) -> int:
    """v mod 3^m in the balanced range [-(3^m - 1)/2, (3^m - 1)/2]."""
    h = (3 ** m - 1) // 2
    return (int(v) + h) % 3 ** m - h


def zcode_fn(kind: str, n: int, nZ=None):
    """Z -> levels on the Z wires after the adder.  ``nZ`` (C10g, 'ours' /
    'ours_ft' only): per-component trits of the wrapped label, Z_a mod 3^nZ_a
    (what :func:`adder_circuit` leaves on a layout with ``nZ``)."""
    if nZ is not None:
        if kind not in ("ours", "ours_ft"):
            raise ValueError("a wrapped Z label needs adder 'ours' / 'ours_ft'")
        if len(nZ) == 3:   # C10i
            nz3 = tuple(int(x) for x in nZ)
            return lambda Z: tuple(l for c, m in zip(Z, nz3)
                                   for l in grid.encode_levels(wrap_balanced(c, m), m))
        nx, ny = int(nZ[0]), int(nZ[1])
        return lambda Z: tuple(grid.encode_levels(wrap_balanced(Z[0], nx), nx)
                               + grid.encode_levels(wrap_balanced(Z[1], ny), ny))
    if kind in ("ours", "ours_ft"):
        return lambda Z: SP.Z_code(Z, N_Z)
    if kind in ("bcrs", "bcrs_ft"):
        off = 3 ** n - 1
        return lambda Z: tuple(bc.unsigned_digits(int(Z[0]) + off, N_Z)
                               + bc.unsigned_digits(int(Z[1]) + off, N_Z))
    raise ValueError(kind)


def wrapped_z_trits(modes) -> tuple:
    """C10g: the fewest per-component Z trits (nZx, nZy), each >= n, such that
    Z -> (Z_a mod 3^nZ_a) is injective on EVERY block Z of the grid (null
    blocks included, so that no physical column of a null block ever shares a
    label with a non-null one; in particular no non-null blocks alias,
    :func:`qnu.truncation.aliased_blocks`).  11 modes: (2, 2); 20 modes:
    (2, 3); 28 modes: (3, 3) (= N_Z, no saving)."""
    from . import truncation as tr
    n = grid.n_trits_needed(modes)
    Zall = [b.Z for b in SP.Wt.z_blocks(modes)]
    nZ = tuple(int(x) for x in tr.joint_label_trits(Zall, lower=(n,) * len(Zall[0])))
    if max(nZ) > N_Z or tr.aliased_blocks(modes, nZ) or len({tuple(c % 3 ** m for c, m in zip(Z, nZ))
                                             for Z in Zall}) != len(Zall):
        raise RuntimeError("no alias-free wrapped Z label within N_Z trits")
    return nZ


def adder_circuit(L: PairLayout, kind: str = "ours") -> Circuit:
    """A: |z1>|z2, pad>|0> -> |z1>|Z>|0> on both components.
    kind: 'ours' (qnu.arith.ripple_adder, native), 'ours_ft' (its exact
    Clifford+T form, arith_bcrs.ours_ripple_adder_exact_ft), 'bcrs' / 'bcrs_ft'
    (balanced BCRS overflow adder, native / Clifford+P9, unsigned output).
    'ours' / 'ours_ft' add mod 3^len(Z_a) per component (no final carry), so
    on a layout with fewer Z trits (``make_layout(nZ=...)``) they leave the
    wrapped label."""
    n = L.n
    C = Circuit(L.k)
    comps = ((L.z1[:n], L.Zx, L.add_anc[0]), (L.z1[n:], L.Zy, L.add_anc[1]))
    if L.Zz:   # C10i
        comps = tuple((L.z1[c * n:(c + 1) * n], Zw, L.add_anc[c]) for c, Zw in enumerate(L.Zc))
    for zw, Zw, anc in comps:
        if kind in ("ours", "ours_ft"):
            nz = len(Zw)
            add = ar.ripple_adder(nz, n_a=n) if kind == "ours" else \
                bc.ours_ripple_adder_exact_ft(nz, n)
            wmap = {**{add.a[i]: zw[i] for i in range(n)},
                    **{add.b[i]: Zw[i] for i in range(nz)}}
            if add.anc:
                wmap[add.anc[0]] = anc
            C.extend(SP.remap(add.circuit, wmap, L.k))
        elif kind in ("bcrs", "bcrs_ft"):
            if N_Z != n + 1 or len(Zw) != N_Z:
                raise ValueError("BCRS overflow adder needs N_Z = n + 1")
            add = bc.balanced_bcrs_adder(n, overflow=True, correct=False,
                                         mode="native" if kind == "bcrs" else "p9")
            wmap = {**{add.a[i]: zw[i] for i in range(n)},
                    **{add.b[i]: Zw[i] for i in range(n)}, add.z: Zw[n], add.c0: anc}
            C.extend(SP.remap(add.circuit, wmap, L.k))
        else:
            raise ValueError(kind)
    return C


def phys_rows(modes, L: PairLayout):
    """Register rows (Nphys, k) of every physical product state, in the order
    of :mod:`qnu.hamiltonians` (index (a1 M + m1) 3M + (a2 M + m2))."""
    M = len(modes)
    codes = [SP.z1_code(z, L.n) for z in modes]
    rows = np.zeros((9 * M * M, L.k), dtype=np.int8)
    i = 0
    for a1 in range(3):
        for m1 in range(M):
            for a2 in range(3):
                for m2 in range(M):
                    rows[i, L.a1] = a1
                    rows[i, L.z1] = codes[m1]
                    rows[i, L.a2] = a2
                    rows[i, L.z2] = codes[m2]
                    i += 1
    return rows


def prune_label(wires: Sequence[int], labels: dict) -> list:
    """Smallest subset S of ``wires`` (positions) such that physical labels with
    different values stay distinct on S.  ``labels``: {label tuple: value}."""
    items = list(labels.items())
    m = len(wires)
    for r in range(0, m + 1):
        for S in itertools.combinations(range(m), r):
            seen = {}
            ok = True
            for lab, val in items:
                key = tuple(lab[s] for s in S)
                if key in seen and abs(seen[key] - val) > 1e-12:
                    ok = False
                    break
                seen.setdefault(key, val)
            if ok:
                return list(S)
    raise RuntimeError("labels not separable")


def _ref_split(refs: Sequence[tuple]) -> tuple:
    """Positions where the references agree (controls) / differ (label)."""
    nz1 = len(refs[0])
    fixed = [q for q in range(nz1) if len({r[q] for r in refs}) == 1]
    vary = [q for q in range(nz1) if q not in fixed]
    return fixed, vary


def flavor_stage(terms, L: PairLayout, params, t: float, phys_zcodes: Sequence[tuple],
                 method: str = "c3_native", prune: bool = True) -> tuple:
    """The middle factor for one set of terms (sharing their reference set).
    Returns (Circuit, info)."""
    refs = sorted({tm.ref for tm in terms})
    fixed, vary = _ref_split(refs)
    lab_wires = list(L.Z) + [L.z1[q] for q in vary]
    ctrl_wires = [L.z1[q] for q in fixed]
    ctrl_vals = [refs[0][q] for q in fixed]
    # angles on every physical label (Z physical, varying trits at every value)
    theta = {}
    for zc in phys_zcodes:
        for vv in itertools.product(range(3), repeat=len(vary)):
            theta[tuple(zc) + vv] = 0.0
    for tm in terms:
        theta[tuple(tm.zcode) + tuple(tm.ref[q] for q in vary)] = 2.0 * params.mu * tm.lam * t
    S = prune_label(lab_wires, theta) if prune else list(range(len(lab_wires)))
    lw = [lab_wires[s] for s in S]
    th_p = {}
    for lab, v in theta.items():
        th_p[tuple(lab[s] for s in S)] = v
    info = {"label_wires": len(lab_wires), "label_pruned": len(lw), "n_ctrl": len(ctrl_wires),
            "n_phys_labels": len(theta),
            "n_angles": len(fl._fuse({k_: v for k_, v in th_p.items()}))}
    pool = list(L.pool)
    if method in ("c3_native", "c3_ft"):
        C = fl.multiplexed_flavor_gate(th_p, lw, L.a1, L.a2, L.k, controls=ctrl_wires,
                                       values=ctrl_vals,
                                       method="anc_native" if method == "c3_native" else "anc_ft",
                                       ancillas=pool)
        _tag_rot(C)
        return C, info
    if method != "fit":
        raise ValueError(method)
    a, b = L.a1, L.a2
    C = Circuit(L.k).extend(fl.relmap(a, b, L.k))
    C.gate(fl.B12, [b], label="fix:B12^dag")
    nca = max(len(ctrl_wires) - 1, 0)
    ranc, h = pool[:nca], pool[nca]
    if ctrl_wires:
        tree, ((yw, yv),) = fl.zero_flag_tree(ctrl_wires, ctrl_vals, ranc, L.k, n_out=1)
    else:
        raise ValueError("fit stage needs at least one fixed reference trit")
    hc = Circuit(L.k)
    SP._sq_into(hc, yw, yv, h, L.k)
    SP._sq_into(hc, b, 2, h, L.k, sign=-1)
    C.extend(tree).extend(hc)
    pts, vals = [], []
    for lab, v in th_p.items():
        for hv in range(3):
            pts.append(tuple(lab) + (hv,))
            vals.append(-v if hv == 2 else 0.0)
    phi, sup = SP.fit_sparse_fourier(pts, vals, len(lw) + 1)
    info["fit_points"], info["fit_lines"] = len(pts), len(sup)
    C.extend(SP.diagonal_walk(phi, lw + [h], L.k, label="rot:Ph"))
    C.extend(hc.inverse()).extend(tree.inverse())
    C.gate(fl.B12, [b], label="fix:B12")
    C.extend(fl.relmap(a, b, L.k).inverse())
    return C, info


def _tag_rot(C: Circuit) -> None:
    """Mark the time-dependent angles of the C3 multiplexer as ``rot:``."""
    for op in C.ops:
        if len(op.targets) == 1 and not op.controls and (
                op.label.startswith("Rz") or op.label.startswith("Ph") or op.label == "global"):
            op.label = "rot:" + op.label


def interleaved_middle(Wc: Circuit, winfo, terms, L: PairLayout, params, t: float,
                       mode: str = "ft") -> Circuit:
    """W M W^dag rebuilt per Z from the segments of a shared-flag Givens W:

        V^dag B12 [ prod_Z  flag_Z . S_Z^dag . D_Z . S_Z . flag_Z^dag ] B12 V,

    D_Z = prod_{terms of Z} exp(-i theta [flag_Z][z1 = ref][t != 2]) on the
    flavor target t (the frame V^dag B12 .. B12 V of every C3 gate commutes
    with the z1-only steps, so one frame serves all blocks).  Exact provided
    the Z flag of W separates Z from EVERY physical Z, null ones included
    (pair_term_circuit builds W that way for this assembly): then S_Z only
    acts on block Z, where S_Z^dag maps fhat_Z onto the reference and its
    complement off it.  (Separating only the non-null Z is not enough: a
    null-Z state can sit on a z1 code of block Z and S_Z^dag would move part
    of it onto the reference.)  Each Z flag is computed once instead of twice.  mode 'ft': flag tree to one flag y over
    (Z flag, z1 trits), h = (y - v)^2 - (t + 1)^2, phase on h = 2 (12 T per
    control, one arbitrary angle per term); 'nt': tree to two flags and a
    3-qutrit diagonal."""
    k = L.k
    a, b = L.a1, L.a2
    used = set()
    for op in Wc.ops:
        used.update(op.targets)
        used.update(op.controls)
    pool = [w for w in L.pool if w not in used] + [w for w in L.pool if w in used]
    C = Circuit(k).extend(fl.relmap(a, b, k))
    C.gate(fl.B12, [b], label="fix:B12^dag")
    ops = Wc.ops
    for seg in winfo.extra["segments"]:
        i0, i1, i2, i3 = seg["ops"]
        fw, fv = seg["flag"]
        steps = Circuit(k, list(ops[i1:i2]))
        C.extend(Circuit(k, list(ops[i0:i1]))).extend(steps.inverse())
        for ti in seg["terms"]:
            tm = terms[ti]
            th = 2.0 * params.mu * tm.lam * t
            cw = [fw] + list(L.z1)
            cv = [fv] + list(tm.ref)
            if mode == "ft":
                # flag-tree ancillas must avoid the live Z-flag wires
                free = [w for w in pool if w not in (fw,) and w not in _live_flag_wires(ops[i0:i1])]
                anc = free[:len(cw) - 1]
                h = free[len(cw) - 1]
                tree, ((yw, yv),) = fl.zero_flag_tree(cw, cv, anc, k, n_out=1)
                hc = Circuit(k)
                SP._sq_into(hc, yw, yv, h, k)
                SP._sq_into(hc, b, 2, h, k, sign=-1)
                C.extend(tree).extend(hc)
                C.gate(qs.phase([0.0, 0.0, -th]), [h], label="rot:Rz(theta)")
                C.extend(hc.inverse()).extend(tree.inverse())
            else:
                free = [w for w in pool if w not in (fw,) and w not in _live_flag_wires(ops[i0:i1])]
                anc = free[:len(cw) - 2]
                tree, flags = fl.zero_flag_tree(cw, cv, anc, k, n_out=2)
                phi = np.zeros((3, 3, 3))
                fvv = tuple(v for _, v in flags)
                phi[fvv + (0,)] = phi[fvv + (1,)] = -th
                C.extend(tree)
                D = fl.diagonal_nq(phi, [w for w, _ in flags] + [b], k)
                for op in D.ops:
                    if len(op.targets) == 1:
                        op.label = "rot:" + op.label
                C.extend(D).extend(tree.inverse())
        C.extend(steps).extend(Circuit(k, list(ops[i2:i3])))
    C.gate(fl.B12, [b], label="fix:B12")
    C.extend(fl.relmap(a, b, k).inverse())
    return C


def _live_flag_wires(flag_ops) -> set:
    """Ancilla wires written by a flag tree (targets of its two-qutrit gates)."""
    out = set()
    for op in flag_ops:
        if len(op.targets) == 2:
            out.add(op.targets[1])
    return out


@dataclass
class PairTerm:
    circuit: Circuit
    layout: PairLayout
    pieces: dict = field(default_factory=dict)    # name -> Circuit (each used once)
    info: dict = field(default_factory=dict)


def pair_term_circuit(modes, params, t: float, *, dE_tol=None, design: str = "givens",
                      mode: str = "nt", adder: str = "ours", flavor: str = "c3_native",
                      layered: bool = False, prune: bool = True, n_pool: int = 12,
                      W_cache=None, assembly: str = "global") -> PairTerm:
    """Build A^dag W M W^dag A (time order: A, W^dag, M, W, A^dag).
    design: 'givens' (stateprep.build_W_givens, flags='shared', ``mode``) or
    'mux' (stateprep.build_W_mux; requires all-zero references, so in (B) it
    implies ``layered``).  ``W_cache``: dict reused across calls (W does not
    depend on t)."""
    n = grid.n_trits_needed(modes)
    L = make_layout(n, n_pool)
    zc = zcode_fn(adder, n)
    terms = SP.prep_terms(modes, dE_tol, n=n, zcode=zc)
    if design == "mux":
        layered = True
    if layered:
        # j-th class of each Z -> layer j, reference 0
        cnt: dict = {}
        layers: dict = {}
        for tm in terms:
            j = cnt.get(tm.Z, 0)
            cnt[tm.Z] = j + 1
            tm.ref = (0,) * (2 * n)
            layers.setdefault(j, []).append(tm)
        groups = [layers[j] for j in sorted(layers)]
    else:
        groups = [terms]
    phys_z = sorted({tuple(zc(b.Z)) for b in SP.Wt.z_blocks(modes)})
    lay = SP.Layout(list(L.z1), list(L.Z), list(L.pool), L.k)
    A = adder_circuit(L, adder)
    C = Circuit(L.k).extend(A)
    pieces = {"adder": A, "adder^dag": A.inverse()}
    info = {"n_terms": len(terms), "n_groups": len(groups), "W": [], "flavor": []}
    for gi, grp in enumerate(groups):
        key = (len(modes), tuple(map(tuple, modes)), design, mode, adder, dE_tol, layered, gi,
               n_pool, assembly)
        if W_cache is not None and key in W_cache:
            Wc, winfo = W_cache[key]
        else:
            if design == "givens":
                # interleaved: D_Z is controlled on the Z flag, so the flag must
                # also exclude null Z (their z1 codes overlap block Z's codes)
                allz = phys_z if assembly == "interleaved" else [tm.zcode for tm in grp]
                Wc, winfo = SP.build_W_givens(grp, lay, mode=mode, flags="shared",
                                              all_zcodes=allz)
            elif design == "mux":
                Wc, winfo = SP.build_W_mux(grp, lay)
            else:
                raise ValueError(design)
            if W_cache is not None:
                W_cache[key] = (Wc, winfo)
        if assembly == "interleaved":
            if design != "givens":
                raise ValueError("interleaved assembly needs the shared-flag Givens W")
            mid = interleaved_middle(Wc, winfo, grp, L, params, t, mode)
            C.extend(mid)
            pieces[f"WMW^dag[{gi}]"] = mid
            info["W"].append(winfo)
            continue
        Mc, finfo = flavor_stage(grp, L, params, t, phys_z, flavor, prune)
        C.extend(Wc.inverse()).extend(Mc).extend(Wc)
        pieces[f"W^dag[{gi}]"] = Wc.inverse()
        pieces[f"flavor[{gi}]"] = Mc
        pieces[f"W[{gi}]"] = Wc
        info["W"].append(winfo)
        info["flavor"].append(finfo)
    C.extend(A.inverse())
    return PairTerm(C, L, pieces, info)


def verify_pair_term(PT: PairTerm, modes, params, t: float, *, dE_tol=None, cols=None,
                     tol: float = 1e-9) -> dict:
    """Columns of the circuit on the physical subspace vs
    :func:`qnu.evolution.U_pair_rank1` (exact, global phase included) and the
    leaked norm per column.  ``cols``: indices of physical basis states
    (default all (3M)^2)."""
    L = PT.layout
    M = len(modes)
    rows0 = phys_rows(modes, L)
    if cols is None:
        cols = np.arange(len(rows0))
    cols = np.asarray(cols)
    rows, amps, tags = SP.sim_sparse(PT.circuit, rows0[cols], np.ones(len(cols)),
                                     np.arange(len(cols)))
    U = EV.U_pair_rank1(modes, params, t, dE_tol=dE_tol).tocsc()
    code_to_m = {SP.z1_code(z, L.n): i for i, z in enumerate(modes)}
    n3 = 3 * M
    others = [w for w in range(L.k) if w not in [L.a1, L.a2] + L.z1 + L.z2]
    ok_anc = ~np.any(rows[:, others], axis=1) if others else np.ones(len(rows), bool)
    z1c = [tuple(r) for r in rows[:, L.z1]]
    z2c = [tuple(r) for r in rows[:, L.z2]]
    m1 = np.array([code_to_m.get(c, -1) for c in z1c])
    m2 = np.array([code_to_m.get(c, -1) for c in z2c])
    phys = ok_anc & (m1 >= 0) & (m2 >= 0)
    idx = np.where(phys, (rows[:, L.a1] * M + m1) * n3 + (rows[:, L.a2] * M + m2), -1)
    leak = np.zeros(len(cols))
    np.add.at(leak, tags[~phys], np.abs(amps[~phys]) ** 2)
    err = 0.0
    for ci, c in enumerate(cols):
        sel = (tags == ci) & phys
        got = np.zeros(n3 * n3, dtype=complex)
        np.add.at(got, idx[sel], amps[sel])
        ref = U[:, int(c)].toarray().ravel()
        err = max(err, float(np.max(np.abs(got - ref))))
    return {"max_err": err, "max_leak": float(leak.max()), "n_cols": len(cols),
            "ok": err < tol and leak.max() < tol}
