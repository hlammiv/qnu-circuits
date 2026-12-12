"""C6e3 model: the assembled (A) circuit with per-register synthesis errors,
simulated as a register-product (classical) evolution built from the gates.

What is simulated
-----------------
The circuit is the M1/L2a (A) circuit (qnu.assembly, ordering 'kg', the C6c
W of qnu.twirl_opt.preset_W, NT gate set), orders 1 and 2.  Every
single-qutrit gate that needs synthesis (not Clifford / T / zeta9-class,
:func:`qnu.twirl._nonexact`; after the :func:`qnu.twirl.merge_1q` peephole of
the cost census) in the twirl pieces is replaced by a perturbed gate:

  component W   the basis change W and W^dag (per register, 4 momentum trits)
  component T   the twirl phases T_1^dag (per register)
  component U   the fixed flag rotations U_2^dag, U_3^dag U_2, U_3 (per register)
  component D   the dt-dependent pair-phase layers D_1..D_3 (flag qutrits;
                rot:pair gates per register pair, rot:onebody per register)

The kinetic layer K, the frames (U_PMNS, D_h) and the antisymmetrizer are
exact here (their errors are common to (A) and (B)).

Error models for one gate U = exp(i A):
  'angle'    U -> U exp(i eps xi A_hat), xi ~ N(0, 1), A_hat = traceless part
             of A over its spectral norm (over/under-rotation along the gate's
             own generator; rms size eps);
  'unitary'  U -> U exp(-i eps H), H a random traceless Hermitian 3 x 3 with
             spectral norm 1 (a nearby unitary at distance ~eps in a random
             direction, as from approximate Clifford+T synthesis).  Applied to
             W and T only; U and D gates (on the flag qutrit) always get
             'angle' errors, which keep the flag structure (see below).

Who shares an error (key of the random draw):
  'det'      deterministic compilation: the draw is keyed by the ideal gate
             matrix only, so equal gates get equal errors on every register,
             at every point and step ("shared" / systematic);
  'reg'      static per qutrit: keyed by (matrix, wire): each register has its
             own fixed error, the same at every point and step (calibration);
  'fresh'    a new draw for every gate occurrence (stochastic).
In 'det' and 'reg' the inverse gate U^dag (W^dag, the backward sweep of order
2) gets the exactly inverse error (compile(U^dag) = compile(U)^dag).

Register-product simulation (exact for these models)
----------------------------------------------------
Each register is the 243-dim space [flavor] x [81 momentum codes] (all codes,
so amplitude on unphysical codes is kept, not dropped).  The pieces are
turned into local matrices computed FROM THE PERTURBED GATES:
  W, W^dag, T^dag   qnu.qutrit_sim.circuit_unitary on the 4 momentum wires;
  U pieces          F^dag (U on f) F with F the exact flag circuit on
                    [4 momentum + 3 pool] wires restricted to a clean pool;
                    angle errors keep U block-diagonal on f = 0 / {1, 2}, so
                    the pool returns clean (checked);
  D pieces          the diagonal on the N flag wires (circuit_unitary, 3^N),
                    applied as a phase table indexed by the flag value f(c)
                    of each register's code c (flags are exact).
The state is an (243,)^N tensor in the circuit frame (mass basis, half-angle
frame).  The construction reproduces the gate-level ProductSupportSim on the
same perturbed circuit (c6e3.py, section 'gate').

Leak: ||(1 - P_A Pi_phys) psi||, P_A the antisymmetrizer and Pi_phys the
projector on physical codes (amplitude on unphysical codes is leak).  The
frames and K are identical exact one-body maps, so the leak can be read in
the circuit frame after every step.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, twirl as TW, twirl_opt as TO  # noqa: E402
from qnu import assembly as AY, stateprep as SP, qutrit_sim as qs  # noqa: E402
from qnu import evolution as EV  # noqa: E402
from qnu.qutrit_sim import Circuit  # noqa: E402

MODES = grid.modes(3, True)
M = len(MODES)
PARAMS = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
R2 = 1 / math.sqrt(2)
VGATE = np.array([[R2, -R2, 0], [R2, R2, 0], [0, 0, 1]], dtype=complex)  # e -> (e+mu)/sqrt2

COMP_OF_PIECE = {"W^dag": "W", "W": "W", "T^dag": "T", "U2^dag": "U", "U3^dag U2": "U",
                 "U3": "U", "D1": "D", "D2": "D", "D3": "D"}
COMPONENTS = ("W", "T", "U", "D")


# ----------------------------------------------------------------------------
# noise
# ----------------------------------------------------------------------------
def _gen(U: np.ndarray) -> np.ndarray:
    """Traceless Hermitian generator A of U = e^{iA} (principal log), / ||A||_2."""
    w, V = np.linalg.eig(U)
    V, _ = np.linalg.qr(V)                       # U normal: orthonormalise degenerate vectors
    lam = np.angle(np.diag(V.conj().T @ U @ V))
    A = (V * lam) @ V.conj().T
    A = 0.5 * (A + A.conj().T)
    A = A - np.trace(A) / 3 * np.eye(3)
    nA = np.linalg.norm(A, 2)
    return A / nA if nA > 1e-12 else A


def _expmi(H: np.ndarray, s: float) -> np.ndarray:
    """exp(i s H) for Hermitian H."""
    w, V = np.linalg.eigh(H)
    return (V * np.exp(1j * s * w)) @ V.conj().T


def _canon(U: np.ndarray) -> bytes:
    """Key of a gate modulo its global phase (a deterministic compiler emits
    the same sequence for gates equal up to a global phase)."""
    a = np.round(np.abs(U), 6).reshape(-1)
    i = int(np.argmax(a))
    z = U.reshape(-1)[i]
    return (np.round(U * (np.conj(z) / abs(z)), 9) + (0.0 + 0.0j)).tobytes()   # no -0.0


class Noise:
    """Perturbs synthesized single-qutrit gates; see module docstring.
    comps: components that get errors; eps: size; model 'angle'/'unitary';
    sharing 'det'/'reg'/'fresh'; seed: realization."""

    def __init__(self, eps: float, model: str = "angle", sharing: str = "reg", seed: int = 0,
                 comps=COMPONENTS):
        if model not in ("angle", "unitary") or sharing not in ("det", "reg", "fresh"):
            raise ValueError((model, sharing))
        self.eps, self.model, self.sharing, self.seed = float(eps), model, sharing, int(seed)
        self.comps = tuple(comps)
        self.counter = 0
        self.n_perturbed = {c: 0 for c in COMPONENTS}

    def _draw(self, key: bytes, base: np.ndarray, comp: str) -> np.ndarray:
        h = hashlib.sha256(key + str(self.seed).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
        model = self.model if comp in ("W", "T") else "angle"
        if model == "angle":
            return _expmi(_gen(base), self.eps * rng.standard_normal())
        X = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        H = 0.5 * (X + X.conj().T)
        H = H - np.trace(H) / 3 * np.eye(3)
        H = H / np.linalg.norm(H, 2)
        return _expmi(H, -self.eps)

    def gate(self, U: np.ndarray, wire: int, comp: str) -> np.ndarray:
        if self.eps == 0 or comp not in self.comps:
            return U
        self.n_perturbed[comp] += 1
        bu, bd = _canon(U), _canon(U.conj().T)
        inv = bd < bu
        base = U.conj().T if inv else U
        key = comp.encode() + (bd if inv else bu)
        if self.sharing == "reg":
            key += b"w%d" % wire
        elif self.sharing == "fresh":
            self.counter += 1
            key += b"#%d" % self.counter
        E = self._draw(key, base, comp)
        Bp = base @ E
        return Bp.conj().T if inv else Bp

    def piece(self, C: Circuit, comp: str) -> Circuit:
        """Copy of C with every synthesized uncontrolled single-qutrit gate perturbed."""
        if self.eps == 0 or comp not in self.comps:
            return C
        out = Circuit(C.k)
        for op in C.ops:
            if op.kind == "gate" and len(op.targets) == 1 and not op.controls \
                    and TW._nonexact(op.U):
                out.ops.append(qs.Op("gate", U=self.gate(op.U, op.targets[0], comp),
                                     targets=op.targets, label=op.label))
            else:
                out.ops.append(op)
        return out


# ----------------------------------------------------------------------------
# setup: ideal pieces, local maps
# ----------------------------------------------------------------------------
def _local(C: Circuit, wires) -> Circuit:
    pos = {w: i for i, w in enumerate(wires)}
    out = Circuit(len(wires))
    for op in C.ops:
        ws = tuple(op.controls) + tuple(op.targets)
        if not all(w in pos for w in ws):
            continue
        out.ops.append(qs.Op("gate", U=op.U, targets=tuple(pos[w] for w in op.targets),
                             controls=tuple(pos[w] for w in op.controls),
                             control_values=op.control_values, label=op.label))
    return out


class Setup:
    """Ideal circuit pieces and the register maps for N registers, step dt,
    order 1 or 2 (ordering 'kg', C6c W, NT)."""

    def __init__(self, N: int, dt: float, order: int, mode: str = "nt"):
        self.N, self.dt, self.order, self.mode = N, dt, order, mode
        self.tw = TW.build_twirl(MODES)
        self.Wd = TO.preset_W(self.tw, mode)
        self.asm = AY.build_assembly(MODES, PARAMS, N, dt, order=order, mode=mode, tw=self.tw,
                                     Wd=self.Wd)
        L = self.L = self.asm.layout
        n = L.n
        self.nq = 2 * n
        self.ncode = 3 ** self.nq
        self.d = 3 * self.ncode
        taus = {"p": dt} if order == 1 else {"f": dt / 2, "m": -dt / 2, "2": dt}
        self.pieces = {}
        for tag, tau in taus.items():
            pc, _, _ = TW.point_pieces(self.tw, PARAMS, tau, N, mode, Wd=self.Wd, layout=L)
            self.pieces[tag] = {name: TW.merge_1q(C) for name, C in pc}
        # register-local wires
        self.mom = [list(L.mom(r)) for r in range(N)]
        self.reg = [list(L.regs[r]) for r in range(N)]
        self.pool = [list(L.anc[r]) for r in range(N)]
        self.fw = [L.flag_wires(r)[1] for r in range(N)]
        # physical codes
        self.code_of_mode = np.array([self._cidx(SP.z1_code(z, n)) for z in MODES])
        # flag map F (exact, register 0) on [mom, pool], clean pool inputs
        fl = _local(self.pieces[next(iter(self.pieces))]["flags"], self.mom[0] + self.pool[0])
        k7 = self.nq + len(self.pool[0])
        Fu = qs.circuit_unitary(fl, k7)
        npool = 3 ** len(self.pool[0])
        self.F0 = Fu.reshape(3 ** k7, self.ncode, npool)[:, :, 0]   # (3^k7, codes)
        # flag value of each code (the f wire is pool position fpos)
        fpos = self.pool[0].index(self.fw[0])
        T = self.F0.reshape((3,) * k7 + (self.ncode,))
        self.fval = np.zeros(self.ncode, dtype=int)
        for c in range(self.ncode):
            nz = np.argwhere(np.abs(T[..., c]) > 0.5)
            assert len(nz) == 1, "flags must map codes to basis states"
            self.fval[c] = nz[0][self.nq + fpos]
        self.k7, self.fpos = k7, fpos
        # basis order: f = 1 codes, f = 2 codes, f = 0 codes
        self.order_codes = np.concatenate([np.nonzero(self.fval == v)[0] for v in (1, 2, 0)])
        self.pos_of_code = np.argsort(self.order_codes)
        self.nf = [int(np.sum(self.fval == v)) for v in (1, 2, 0)]
        self.n12 = self.nf[0] + self.nf[1]
        self.phys = np.sort(self.pos_of_code[self.code_of_mode])
        self.phys_pos = self.pos_of_code[self.code_of_mode]   # mode m -> position
        # frames and kinetic (exact; local 243 x 243 in the permuted basis)
        self.frame_in = self._loc243(self.asm.frame_in)
        self.frame_out = self._loc243(self.asm.frame_out)
        self.kin_full = np.diag(self._loc243(self.asm.kin_full))
        self.kin_half = np.diag(self._loc243(self.asm.kin_half)) if order == 2 else None
        for K in (self.kin_full, self.kin_half):
            if K is not None:
                assert abs(np.abs(K) - 1).max() < 1e-12

    def _cidx(self, code) -> int:
        v = 0
        for x in code:
            v = 3 * v + int(x)
        return v

    def _perm243(self, A: np.ndarray) -> np.ndarray:
        p = (np.arange(3)[:, None] * self.ncode + self.order_codes[None, :]).reshape(-1)
        return A[np.ix_(p, p)]

    def _loc243(self, C: Circuit) -> np.ndarray:
        Cl = _local(C, self.reg[0])
        n_r0 = sum(1 for op in C.ops if set(tuple(op.controls) + tuple(op.targets))
                   & set(self.reg[0] + self.pool[0]))
        if len(Cl.ops) != n_r0:
            raise ValueError("piece uses ancillas")
        return self._perm243(qs.circuit_unitary(Cl, 1 + self.nq))

    def loc_mom(self, C: Circuit, r: int) -> np.ndarray:
        """81 x 81 (permuted basis) of the part of C on register r's momentum wires."""
        Cl = _local(C, self.mom[r])
        A = qs.circuit_unitary(Cl, self.nq)
        return A[np.ix_(self.order_codes, self.order_codes)]

    def loc_flag(self, C: Circuit, r: int) -> np.ndarray:
        """F^dag (gates of C on register r's f wire) F: n12 x n12 block (checked
        identity on f = 0 codes and clean pool)."""
        U = np.eye(3, dtype=complex)
        for op in C.ops:
            if op.targets == (self.fw[r],) and not op.controls:
                U = op.U @ U
            elif self.fw[r] in tuple(op.targets) + tuple(op.controls):
                raise ValueError("unexpected multi-qutrit gate on f")
        T = self.F0.reshape((3,) * self.k7 + (self.ncode,))
        ax = self.nq + self.fpos
        T2 = np.moveaxis(np.tensordot(U, T, axes=([1], [ax])), 0, ax)
        A = self.F0.conj().T @ T2.reshape(3 ** self.k7, self.ncode)
        A = A[np.ix_(self.order_codes, self.order_codes)]
        n12 = self.n12
        ph0 = A[n12, n12]
        off = max(np.abs(A[n12:, :n12]).max(), np.abs(A[:n12, n12:]).max(),
                  np.abs(A[n12:, n12:] - ph0 * np.eye(self.ncode - n12)).max())
        assert off < 1e-12, off
        blk = A[:n12, :n12]
        assert np.abs(blk.conj().T @ blk - np.eye(n12)).max() < 1e-10
        return blk, ph0

    def diag_flags(self, C: Circuit) -> np.ndarray:
        """Phase table Phi[f_0, ..., f_{N-1}] (shape (3,)*N) of a D piece."""
        Cl = _local(C, self.fw)
        if len(Cl.ops) != len(C.ops):
            raise ValueError("D piece must act on flag wires only")
        A = qs.circuit_unitary(Cl, self.N)
        dg = np.diag(A)
        assert np.abs(A - np.diag(dg)).max() < 1e-12, "D piece must be diagonal"
        return dg.reshape((3,) * self.N)


# ----------------------------------------------------------------------------
# point operations
# ----------------------------------------------------------------------------
def point_ops(S: Setup, noise: Noise, kind: str) -> list:
    """Operation list of one point (time order).  kind (order 1): 'p';
    (order 2): 'fwd', 'mid', 'bwd'.  Ops: ('1b', [81 x 81 per register]),
    ('sub', [(n12 x n12 block, f = 0 phase) per register]), ('diag', Phi)."""
    def pc(tag, name):
        return noise.piece(S.pieces[tag][name], COMP_OF_PIECE[name])

    def mom(C, inverse=False):
        C = C.inverse() if inverse else C
        return ("1b", [S.loc_mom(C, r) for r in range(S.N)])

    def flag(C, inverse=False):
        C = C.inverse() if inverse else C
        return ("sub", [S.loc_flag(C, r) for r in range(S.N)])

    def dg(C, inverse=False):
        C = C.inverse() if inverse else C
        return ("diag", S.diag_flags(C))

    fixed_static = noise.sharing != "fresh"
    if kind in ("p", "fwd"):
        tag = "p" if kind == "p" else "f"
        W = pc(tag, "W")
        Wdag = W.inverse() if fixed_static else pc(tag, "W^dag")
        return [mom(Wdag), dg(pc(tag, "D1")), flag(pc(tag, "U2^dag")), dg(pc(tag, "D2")),
                flag(pc(tag, "U3^dag U2")), dg(pc(tag, "D3")), flag(pc(tag, "U3")), mom(W),
                mom(pc(tag, "T^dag"))]
    if kind == "mid":
        W = pc("f", "W")
        Wdag = W.inverse() if fixed_static else pc("f", "W^dag")
        return [mom(Wdag), dg(pc("f", "D1")), flag(pc("f", "U2^dag")), dg(pc("f", "D2")),
                flag(pc("f", "U3^dag U2")), dg(pc("2", "D3")),
                flag(pc("m", "U3^dag U2"), True), dg(pc("m", "D2"), True),
                flag(pc("m", "U2^dag"), True), dg(pc("m", "D1"), True), mom(W)]
    if kind == "bwd":
        # inverse of the point at -tau, in time order:
        # T, W^-1, U3^-1, D3^-1, (U3^dag U2)^-1, D2^-1, (U2^dag)^-1, D1^-1, (W^dag)^-1
        W = pc("m", "W")
        Wdag = W.inverse() if fixed_static else pc("m", "W^dag")
        return [mom(pc("m", "T^dag"), True), mom(W, True), flag(pc("m", "U3"), True),
                dg(pc("m", "D3"), True), flag(pc("m", "U3^dag U2"), True),
                dg(pc("m", "D2"), True), flag(pc("m", "U2^dag"), True),
                dg(pc("m", "D1"), True), mom(Wdag, True)]
    raise ValueError(kind)


def step_kinds(S: Setup) -> list:
    L = S.tw.L
    if S.order == 1:
        return ["p"] * L
    return ["fwd"] * (L - 1) + ["mid"] + ["bwd"] * (L - 1)


# ----------------------------------------------------------------------------
# register-product simulator
# ----------------------------------------------------------------------------
class RegSim:
    """State: (d,)*N tensor, d = 3 * 81 (flavor-major, codes in Setup order)."""

    def __init__(self, S: Setup, noise: Noise):
        self.S, self.noise = S, noise
        self.pend = [None] * S.N
        self._static = None
        if noise.sharing != "fresh":
            self._static = {k: point_ops(S, noise, k) for k in set(step_kinds(S))}

    # -- tensor primitives ---------------------------------------------------
    def _view(self, T, r):
        """(pre, 3, 81, post) view of T around register axis r (no copy)."""
        S = self.S
        sh = T.shape
        pre = int(np.prod(sh[:r], dtype=np.int64))
        post = int(np.prod(sh[r + 1:], dtype=np.int64))
        return np.ascontiguousarray(T).reshape(pre, 3, S.ncode, post)

    def _axis_mom(self, T, A, r):
        """Apply A (81 x 81, flavor identity) to register r."""
        sh = T.shape
        return np.matmul(A, self._view(T, r)).reshape(sh)

    def _axis_sub(self, T, Bp, r):
        S = self.S
        n12 = S.n12
        B, ph0 = Bp
        sh = T.shape
        X = self._view(T, r)
        X[:, :, :n12, :] = np.matmul(B, X[:, :, :n12, :])
        if abs(ph0 - 1) > 1e-15:
            X[:, :, n12:, :] *= ph0
        return X.reshape(sh)

    def _axis_full(self, T, A, r):
        X = np.moveaxis(T, r, 0)
        sh = X.shape
        Y = A @ X.reshape(sh[0], -1)
        return np.moveaxis(Y.reshape(sh), 0, r)

    def _axis_diag(self, T, v, r):
        shp = [1] * T.ndim
        shp[r] = len(v)
        return T * v.reshape(shp)

    def flush(self, T):
        for r in range(self.S.N):
            if self.pend[r] is not None:
                T = self._axis_mom(T, self.pend[r], r)
                self.pend[r] = None
        return T

    def apply_ops(self, T, ops):
        S = self.S
        for kind, data in ops:
            if kind == "1b":
                for r in range(S.N):
                    self.pend[r] = data[r] if self.pend[r] is None else data[r] @ self.pend[r]
                continue
            T = self.flush(T)
            if kind == "sub":
                for r in range(S.N):
                    T = self._axis_sub(T, data[r], r)
            elif kind == "diag":
                T = self._apply_diag(T, data)
        return T

    def _apply_diag(self, T, Phi):
        S = self.S
        b = [slice(0, S.nf[0]), slice(S.nf[0], S.n12), slice(S.n12, S.ncode)]
        fl = [1, 2, 0]
        N = S.N
        T = T.reshape(sum(((3, S.ncode) for _ in range(N)), ()))
        for blk in itertools.product(range(3), repeat=N):
            ph = Phi[tuple(fl[x] for x in blk)]
            if abs(ph - 1) < 1e-15:
                continue
            idx = sum(((slice(None), b[x]) for x in blk), ())
            T[idx] *= ph
        return T.reshape((S.d,) * N)

    # -- evolution -------------------------------------------------------------
    def body(self, T):
        for kind in step_kinds(self.S):
            ops = self._static[kind] if self._static is not None else point_ops(self.S, self.noise, kind)
            T = self.apply_ops(T, ops)
        return self.flush(T)

    def kin(self, T, half=False):
        K = self.S.kin_half if half else self.S.kin_full
        for r in range(self.S.N):
            T = self._axis_diag(T, K, r)
        return T

    def load(self, psi_phys: np.ndarray):
        """Physical product-space state ((3M)^N,) -> circuit-frame tensor."""
        S = self.S
        N = S.N
        P = psi_phys.reshape((3, M) * N)
        T = np.zeros((3, S.ncode) * N, dtype=complex)
        T[np.ix_(*([np.arange(3), S.phys_pos] * N))] = P
        T = T.reshape((S.d,) * N)
        for r in range(N):
            T = self._axis_full(T, S.frame_in, r)
        return T

    def readout(self, T) -> np.ndarray:
        """Tail (K/2 for order 2, frame_out), then the physical-code part."""
        S = self.S
        if S.order == 2:
            T = self.kin(T, half=True)
        for r in range(S.N):
            T = self._axis_full(T, S.frame_out, r)
        return self.phys_part(T)

    def phys_part(self, T) -> np.ndarray:
        S = self.S
        N = S.N
        X = T.reshape((3, S.ncode) * N)
        return np.ascontiguousarray(X[np.ix_(*([np.arange(3), S.phys_pos] * N))]).reshape(-1)

    def leak(self, T) -> float:
        """||(1 - P_A Pi_phys) psi|| (frame-independent: frames and K are
        identical exact one-body maps that keep the physical codes)."""
        S = self.S
        v = self.phys_part(T)
        a = EV.apply_antisymmetrizer(v, 3 * M, S.N)
        X = np.array(T).reshape((3, S.ncode) * S.N)
        X[np.ix_(*([np.arange(3), S.phys_pos] * S.N))] = 0.0
        unphys = float(np.vdot(X, X).real)                 # weight on unphysical codes
        self.last_unphys = math.sqrt(unphys)
        return math.sqrt(unphys + float(np.linalg.norm(v - a)) ** 2)

    def run(self, psi_phys, n_steps: int, record=(), callback=None):
        """Evolve; returns {'leak': [per step], 'leak_unphys': [per step: norm on
        unphysical codes], 'states': {j: physical vector}}."""
        T = self.load(psi_phys)
        out = {"leak": [], "leak_unphys": [], "states": {}}
        for j in range(1, n_steps + 1):
            if self.S.order == 1:
                T = self.kin(T)
            else:
                T = self.kin(T, half=(j == 1))
            T = self.body(T)
            out["leak"].append(self.leak(T))
            out["leak_unphys"].append(self.last_unphys)
            if j in record:
                out["states"][j] = self.readout(T)
            if callback is not None:
                callback(j, T)
        return out


# ----------------------------------------------------------------------------
# gate-level cross-check: the same perturbed pieces as one circuit
# ----------------------------------------------------------------------------
def perturbed_assembly(S: Setup, noise: Noise) -> AY.Assembly:
    """Copy of S.asm whose point bodies are built from the perturbed pieces
    exactly as :func:`point_ops` uses them (static sharing only)."""
    if noise.sharing == "fresh":
        raise ValueError("gate-level cross-check: static sharing only")
    import copy

    def pc(tag, name):
        return noise.piece(S.pieces[tag][name], COMP_OF_PIECE[name])

    def cat(parts):
        C = Circuit(S.L.k)
        for P in parts:
            C.extend(P)
        return C

    def point(tag):
        W = pc(tag, "W")
        p = S.pieces[tag]
        return [W.inverse(), p["flags"], pc(tag, "D1"), pc(tag, "U2^dag"), pc(tag, "D2"),
                pc(tag, "U3^dag U2"), pc(tag, "D3"), pc(tag, "U3"), p["flags^dag"], W,
                pc(tag, "T^dag")]
    asm = copy.copy(S.asm)
    if S.order == 1:
        asm.bodies = {"point": cat(point("p"))}
    else:
        f = point("f")
        b = [P.inverse() for P in reversed(point("m"))]
        mid = f[:6] + [pc("2", "D3")] + b[5:]
        asm.bodies = {"fwd": cat(f), "mid": cat(mid), "bwd": cat(b)}
    return asm
