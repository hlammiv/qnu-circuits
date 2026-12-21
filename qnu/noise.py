"""L5b (opt-in): stochastic qutrit noise for gate-level circuits.

A Monte Carlo trajectory emulator on top of :func:`qnu.stateprep.sim_sparse`.
Each trajectory is one independent input state (a ``tag``); the batch of
trajectories is held as sparse rows (levels of all k qutrits), so nothing of
size 3^k is formed.  Every noise operator used here is monomial or diagonal,
so noise never makes the state denser by itself; only the following gates do.

Noise model (:class:`NoiseModel`), applied gate by gate in an ASAP schedule:

* **depolarizing**: after every m-qutrit gate (m = 1, 2), with probability
  ``p1`` / ``p2`` a uniformly random non-identity Weyl operator
  X^a Z^b (8 for one qutrit, 80 for two) is applied.  This is the
  Pauli(Weyl)-twirled form of any gate error; the process fidelity of the
  gate is 1 - p.
* **amplitude damping (T1)**: |1> -> |0> with lifetime ``T1_10`` and
  |2> -> |1> with lifetime ``T1_21``, on every wire for the time it spends
  idle and inside gates.  Unravelled exactly as quantum jumps (Kraus
  K0 = diag(1, sqrt(1-g1), sqrt(1-g2)), K1 = sqrt(g1)|0><1|,
  K2 = sqrt(g2)|1><2|).  Wires are clocked lazily: before a gate a wire is
  damped for the idle time since it was last touched, and after the gate for
  the gate duration.
* **virtual diagonal gates** (``virtual_diag``): diagonal single-qutrit gates
  are frame changes (zero duration, no error), as on superconducting
  hardware.
* **pruning** (``prune``, off by default): rows with |amp|^2 below the
  threshold are dropped after every gate and the trajectory renormalized; the
  dropped weight is recorded per trajectory (``pruned``).  The no-jump
  damping factor spoils the exact cancellations of uncomputation at the
  1 - sqrt(1 - gamma) level, which otherwise leaves a growing tail of
  tiny-amplitude rows.
* **readout**: a 3 x 3 confusion matrix A[i, j] = P(read i | level j), the
  same on every qutrit, applied when shots are sampled.

The averages over trajectories reproduce the density-matrix evolution of the
same channels (unbiased; error ~ 1/sqrt(n_traj)).  ``NoiseModel.scaled(lam)``
multiplies every gate and decay rate by lam (not the readout): the noise
amplification used for zero-noise extrapolation.

Mitigation helpers: :func:`readout_inverse` (single-qutrit confusion
inverse), :func:`richardson`, :func:`decoherence_renorm` (Turro et al.,
arXiv:2407.13914, eq. 23).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from . import stateprep as SP
from .qutrit_sim import Circuit

__all__ = ["NoiseModel", "TrajectorySim", "readout_inverse", "richardson",
           "decoherence_renorm", "weyl_list"]

OMEGA = np.exp(2j * np.pi / 3)


@dataclass(frozen=True)
class NoiseModel:
    p1: float = 0.0               # 1q depolarizing probability per gate
    p2: float = 0.0               # 2q depolarizing probability per gate
    t1g: float = 0.0              # 1q gate duration (us)
    t2g: float = 0.0              # 2q gate duration (us)
    T1_10: float = math.inf       # |1> -> |0> lifetime (us)
    T1_21: float = math.inf       # |2> -> |1> lifetime (us)
    readout: tuple | None = None  # 3x3 confusion, rows = read level, cols = true level
    virtual_diag: bool = True

    def scaled(self, lam: float) -> "NoiseModel":
        return replace(self, p1=min(1.0, self.p1 * lam), p2=min(1.0, self.p2 * lam),
                       T1_10=self.T1_10 / lam, T1_21=self.T1_21 / lam)

    @property
    def A(self) -> np.ndarray | None:
        return None if self.readout is None else np.asarray(self.readout, dtype=float)

    @property
    def damping(self) -> bool:
        return math.isfinite(self.T1_10) or math.isfinite(self.T1_21)


def weyl_list(m: int) -> np.ndarray:
    """(9^m - 1, 2m) array of the non-identity Weyl labels (a_1..a_m, b_1..b_m)."""
    out = []
    for i in range(1, 9 ** m):
        d = [(i // 3 ** j) % 3 for j in range(2 * m)]
        out.append(d)
    return np.array(out, dtype=np.int64)


_WEYL = {1: weyl_list(1), 2: weyl_list(2)}


def _is_diag(U) -> bool:
    return U.shape == (3, 3) and np.allclose(U - np.diag(np.diag(U)), 0, atol=1e-14)


class TrajectorySim:
    """n_traj trajectories of one input state (rows, amps) under ``model``."""

    def __init__(self, k: int, model: NoiseModel, n_traj: int, rows0, amps0=None,
                 rng: np.random.Generator | None = None, prune: float = 0.0):
        self.k, self.model, self.B = k, model, int(n_traj)
        self.prune = float(prune)        # drop rows with |amp|^2 < prune after each gate
        self.rng = np.random.default_rng() if rng is None else rng
        rows0 = np.atleast_2d(np.asarray(rows0, dtype=np.int8))
        amps0 = np.ones(len(rows0), dtype=complex) if amps0 is None else np.asarray(amps0, complex)
        amps0 = amps0 / np.linalg.norm(amps0)
        n0 = len(rows0)
        self.rows = np.tile(rows0, (self.B, 1))
        self.amps = np.tile(amps0, self.B)
        self.tags = np.repeat(np.arange(self.B), n0)
        self.clock = np.zeros(k)         # time up to which each wire is damped
        self.n_err = np.zeros(self.B, dtype=np.int64)    # depolarizing events
        self.n_jump = np.zeros(self.B, dtype=np.int64)   # T1 jumps
        self.pruned = np.zeros(self.B)                     # weight dropped by ``prune``
        self.max_rows = len(self.rows)

    def copy(self) -> "TrajectorySim":
        c = object.__new__(TrajectorySim)
        c.__dict__.update(self.__dict__)
        for a in ("rows", "amps", "tags", "clock", "n_err", "n_jump", "pruned"):
            setattr(c, a, getattr(self, a).copy())
        return c

    # -- noise pieces -------------------------------------------------------
    def _weyl(self, wires, hit: np.ndarray) -> None:
        """Apply a random non-identity Weyl operator on ``wires`` in the trajectories ``hit``."""
        m = len(wires)
        lab = _WEYL[m][self.rng.integers(0, 9 ** m - 1, size=self.B)]
        lab[~hit] = 0
        self.n_err += hit
        sel = hit[self.tags]
        if not sel.any():
            return
        tg = self.tags[sel]
        ph = np.zeros(sel.sum(), dtype=np.int64)
        sub = self.rows[sel]
        for j, q in enumerate(wires):
            a, b = lab[tg, j], lab[tg, m + j]
            lev = (sub[:, q].astype(np.int64) + a) % 3
            sub[:, q] = lev
            ph += b * lev
        self.rows[sel] = sub
        self.amps[sel] *= OMEGA ** (ph % 3)

    def _damp(self, q: int, tau: float) -> None:
        M = self.model
        if tau <= 0 or not M.damping:
            return
        g1 = -math.expm1(-tau / M.T1_10) if math.isfinite(M.T1_10) else 0.0
        g2 = -math.expm1(-tau / M.T1_21) if math.isfinite(M.T1_21) else 0.0
        lev = self.rows[:, q]
        w = np.abs(self.amps) ** 2
        nrm = np.bincount(self.tags, w, minlength=self.B)
        P1 = g1 * np.bincount(self.tags, w * (lev == 1), minlength=self.B) / nrm
        P2 = g2 * np.bincount(self.tags, w * (lev == 2), minlength=self.B) / nrm
        u = self.rng.random(self.B)
        j1, j2 = u < P1, (u >= P1) & (u < P1 + P2)
        self.n_jump += j1 | j2
        r1, r2 = j1[self.tags], j2[self.tags]
        keep = (~r1 & ~r2) | (r1 & (lev == 1)) | (r2 & (lev == 2))
        nj = ~r1 & ~r2
        fac = np.array([1.0, math.sqrt(1 - g1), math.sqrt(1 - g2)])
        self.amps = np.where(nj, self.amps * fac[lev], self.amps)
        lev = lev.copy()
        lev[r1 & (lev == 1)] = 0
        lev[r2 & (lev == 2)] = 1
        self.rows[:, q] = lev
        self.rows, self.amps, self.tags = self.rows[keep], self.amps[keep], self.tags[keep]
        self._renorm()

    def _renorm(self) -> None:
        nrm = np.bincount(self.tags, np.abs(self.amps) ** 2, minlength=self.B)
        self.amps = self.amps / np.sqrt(nrm[self.tags])

    # -- circuit ------------------------------------------------------------
    def run(self, C: Circuit) -> "TrajectorySim":
        M = self.model
        for op in C.ops:
            wires = tuple(op.controls) + tuple(op.targets)
            m = len(wires)
            virtual = M.virtual_diag and m == 1 and _is_diag(op.U)
            dur = 0.0 if virtual else (M.t1g if m == 1 else M.t2g)
            start = float(self.clock[list(wires)].max())
            for q in wires:
                self._damp(q, start - self.clock[q])
            n_before = len(self.rows)
            self.rows, self.amps, self.tags = SP.sim_sparse(
                SimpleNamespace(ops=[op]), self.rows, self.amps, self.tags)
            if self.prune > 0 and (len(self.rows) != n_before or self.model.damping):
                w = np.abs(self.amps) ** 2
                small = w < self.prune
                if small.any():
                    lost = np.bincount(self.tags[small], w[small], minlength=self.B)
                    self.pruned += lost
                    keep = ~small
                    self.rows, self.amps, self.tags = self.rows[keep], self.amps[keep], self.tags[keep]
                    self._renorm()
            if not virtual:
                p = M.p1 if m == 1 else M.p2
                if m > 2:
                    raise ValueError("gates on more than two qutrits are not modelled")
                if p > 0:
                    self._weyl(wires, self.rng.random(self.B) < p)
            for q in wires:
                self._damp(q, dur)
                self.clock[q] = start + dur
            self.max_rows = max(self.max_rows, len(self.rows))
        return self

    def finish(self) -> "TrajectorySim":
        """Damp every wire up to the end of the circuit (the measurement)."""
        T = float(self.clock.max())
        for q in range(self.k):
            self._damp(q, T - self.clock[q])
            self.clock[q] = T
        return self

    @property
    def duration(self) -> float:
        return float(self.clock.max())

    # -- measurement --------------------------------------------------------
    def probabilities(self) -> tuple:
        """(rows, probs, tags) after merging; probs sum to 1 per tag."""
        return self.rows, np.abs(self.amps) ** 2, self.tags

    def sample(self, shots_per_traj: int, *, readout: bool = True) -> np.ndarray:
        """Shots (B * shots_per_traj, k) int8: per trajectory, levels drawn from
        its Born distribution, then every qutrit passed through the readout
        confusion (if ``readout`` and the model has one)."""
        rows, p, tags = self.probabilities()
        order = np.argsort(tags, kind="stable")
        rows, p, tags = rows[order], p[order], tags[order]
        cum = np.cumsum(p)
        start = np.searchsorted(tags, np.arange(self.B))
        base = np.concatenate([[0.0], cum])[start]
        u = self.rng.random((self.B, shots_per_traj))
        target = base[:, None] + u * np.bincount(tags, p, minlength=self.B)[:, None]
        idx = np.searchsorted(cum, target.ravel(), side="right")
        idx = np.minimum(idx, len(rows) - 1)
        # guard round-off at the tag edges
        idx = np.clip(idx, np.repeat(start, shots_per_traj),
                      np.repeat(np.r_[start[1:], len(rows)] - 1, shots_per_traj))
        S = rows[idx].copy()
        A = self.model.A
        if readout and A is not None:
            cA = np.cumsum(A, axis=0)              # (3 read, 3 true)
            u = self.rng.random(S.shape)
            S = (u[..., None] > cA[:, S.astype(np.int64)].transpose(1, 2, 0)).sum(-1).astype(np.int8)
        return S


# ----------------------------------------------------------------------------
# mitigation helpers
# ----------------------------------------------------------------------------
def readout_inverse(A) -> np.ndarray:
    return np.linalg.inv(np.asarray(A, dtype=float))


def richardson(lams, vals) -> float:
    """Value at lam = 0 of the polynomial through (lams, vals) (degree len - 1)."""
    lams = np.asarray(lams, float)
    vals = np.asarray(vals, float)
    out = 0.0
    for i, li in enumerate(lams):
        w = np.prod([lj / (lj - li) for j, lj in enumerate(lams) if j != i])
        out += w * vals[i]
    return float(out)


def decoherence_renorm(p_noisy, p_id_noisy, p_id_exact, d):
    """Turro et al. eq. (23): P_ex - d = (P_id_ex - d) / (P_id_noisy - d) * (P_noisy - d)."""
    p_noisy, p_id_noisy = np.asarray(p_noisy, float), np.asarray(p_id_noisy, float)
    return d + (np.asarray(p_id_exact, float) - d) / (p_id_noisy - d) * (p_noisy - d)
