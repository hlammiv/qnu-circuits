"""L1i: the pairwise product of qnu.pairwise.PairwiseProduct restricted to one
total-momentum sector of the first-quantized space.

Every factor (kinetic, pair) conserves total momentum, so a state that starts
in momentum sector Z stays in the span of the product basis states
|s_1 ... s_N> with sum_r p(s_r) = Z (s = flavor * M + mode).  That span has
dimension D ~ N! dim(Fock sector) (plus configurations with repeated
orbitals), far below (3M)^N: for N = 5 on 11 modes, Z = (6, 0), D ~ 4e5
instead of 3.9e7.  A k-register factor acts, for fixed spectator registers,
on one complete momentum block of the k-register space, so it is a batched
dense matmul per block.  Results equal PairwiseProduct restricted to the
sector (checked in validate()).

The basis is indexed by the flat tensor index key = sum_r s_r n^(N-1-r), so
vectors convert to/from PairwiseProduct tensors by v_full.ravel()[keys].
"""
import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import hamiltonians as HM, pairwise as PW  # noqa: E402

NF = HM.NF


class SectorPW:
    def __init__(self, modes, params, N, Z, *, dE_tol=None, kinetic=True):
        self.modes, self.N, self.Z = [tuple(z) for z in modes], N, tuple(Z)
        M = len(modes)
        self.n = n = NF * M
        mom = np.array([modes[s % M] for s in range(n)])            # (n, d)
        self.mom = mom
        # configurations: mode tuples with total momentum Z, times flavors
        mt = np.array(list(itertools.product(range(M), repeat=N)))
        tot = np.array(modes)[mt].sum(axis=1)
        mt = mt[np.all(tot == np.array(Z), axis=1)]
        fl = np.array(list(itertools.product(range(NF), repeat=N)))
        S = (fl[None, :, :] * M + mt[:, None, :]).reshape(-1, N)
        self.w = n ** np.arange(N - 1, -1, -1, dtype=np.int64)
        keys = S @ self.w
        o = np.argsort(keys)
        self.keys, self.S = keys[o], S[o]
        self.D = len(self.keys)
        self.h1 = HM.h_kin_1(modes, params).toarray() if kinetic else np.zeros((n, n), complex)
        self.h2 = HM.H_nunu(modes, params, dE_tol=dE_tol).toarray()
        self.kinetic = kinetic
        self._struct = {}
        self._ucache = {}
        self.pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        self.perms = list(itertools.permutations(range(N)))
        self.signs = np.array([PW.perm_sign(p) for p in self.perms], dtype=float)
        self._permidx = None

    # -- block structure of a register subset -------------------------------
    def _blocks_of(self, k):
        """momentum blocks of the k-register space (k = 1, 2): list of index arrays."""
        n = self.n
        if k == 1:
            sub = np.arange(n)
            P = self.mom
        else:
            a, b = np.divmod(np.arange(n * n), n)
            sub = np.arange(n * n)
            P = self.mom[a] + self.mom[b]
        _, lab = np.unique(P, axis=0, return_inverse=True)
        lab = lab.ravel()
        return [sub[lab == L] for L in range(lab.max() + 1)], lab

    def _structure(self, regs):
        regs = tuple(sorted(regs))
        if regs in self._struct:
            return self._struct[regs]
        n, k = self.n, len(regs)
        blocks, lab = self._blocks_of(k)
        loc = np.zeros(len(self.keys), dtype=np.int64)
        spect = self.keys.copy()
        for r in regs:
            loc = loc * n + self.S[:, r]
            spect -= self.S[:, r] * self.w[r]
        blk = lab[loc]
        posin = np.empty(n ** k, dtype=np.int64)
        for bl in blocks:
            posin[bl] = np.arange(len(bl))
        pos = posin[loc]
        order = np.lexsort((pos, spect, blk))
        out = []
        start = 0
        blk_sorted = blk[order]
        for L in np.unique(blk_sorted):
            cnt = int(np.sum(blk_sorted == L))
            b = len(blocks[L])
            assert cnt % b == 0
            idx = order[start:start + cnt].reshape(cnt // b, b)
            assert np.all(pos[idx] == np.arange(b)[None, :])
            out.append((L, idx))
            start += cnt
        self._struct[regs] = (blocks, out)
        return self._struct[regs]

    def _block_U(self, which, tau, blocks):
        key = (which, None if tau is None else round(tau, 14))
        if key not in self._ucache:
            h = self.h1 if which == "K" else self.h2
            Us = []
            for bl in blocks:
                hb = h[np.ix_(bl, bl)]
                if tau is None:
                    Us.append(hb)
                else:
                    e, v = np.linalg.eigh(hb)
                    Us.append((v * np.exp(-1j * tau * e)) @ v.conj().T)
            self._ucache[key] = Us
        return self._ucache[key]

    def check_blocks(self):
        """h1, h2 have no elements between momentum blocks."""
        dev = 0.0
        for k, h in ((1, self.h1), (2, self.h2)):
            blocks, lab = self._blocks_of(k)
            mask = lab[:, None] != lab[None, :]
            dev = max(dev, float(np.abs(h[mask]).max()) if mask.any() else 0.0)
        return dev

    @staticmethod
    def _blockmul(U, v, idx):
        """v[idx] <- U acting on the block axis of v[idx] (idx: (g, b))."""
        x = v[idx]                                   # (g, b) or (g, b, k)
        g, b = idx.shape
        if v.ndim == 1:
            v[idx] = x @ U.T
        else:
            k = x.shape[2]
            y = U @ x.transpose(1, 0, 2).reshape(b, g * k)
            v[idx] = y.reshape(b, g, k).transpose(1, 0, 2)

    def apply_regs(self, which, tau, v, regs):
        blocks, out = self._structure(regs)
        Us = self._block_U(which, tau, blocks)
        v = v.copy()
        for L, idx in out:
            self._blockmul(Us[L], v, idx)
        return v

    def apply_H(self, v):
        out = np.zeros_like(v)
        for r in range(self.N):
            out += self._apply_h("K", v, (r,))
        for p in self.pairs:
            out += self._apply_h("P", v, p)
        return out

    def _apply_h(self, which, v, regs):
        blocks, out = self._structure(regs)
        hs = self._block_U(which, None, blocks)
        w = np.zeros_like(v)
        for L, idx in out:
            w[idx] = v[idx] @ hs[L].T if v.ndim == 1 else np.einsum("qp,gpk->gqk", hs[L], v[idx])
        return w

    # -- antisymmetrizer ------------------------------------------------------
    def permidx(self):
        if self._permidx is None:
            out = []
            for p in self.perms:
                kp = self.S[:, list(p)] @ self.w
                out.append(np.searchsorted(self.keys, kp))
            self._permidx = out
        return self._permidx

    def antisymmetrize(self, v):
        out = np.zeros_like(v)
        for s, ix in zip(self.signs, self.permidx()):
            out += s * v[ix]
        return out / len(self.perms)

    def leak(self, v):
        """||(1 - P_A) v|| (per column).  Uses the Fock isometry Q of the sector
        (P_A = Q Q^dag on this momentum sector) if set_isometry() was called."""
        if getattr(self, "Q", None) is not None:
            d = v - self.Q @ (self.QH @ v)
            return np.linalg.norm(d.reshape(self.D, -1), axis=0)
        d = v - self.antisymmetrize(v)
        return np.linalg.norm(d.reshape(self.D, -1), axis=0)

    # -- Fock isometry ----------------------------------------------------------
    def isometry(self, sector):
        """D x dim(sector) matrix (scipy.sparse) of the antisymmetrised images
        (same convention as qnu.nbody.first_quantized_isometry)."""
        import scipy.sparse as sp
        occ = sector.occ.astype(np.int64)
        rows, cols, vals = [], [], []
        wgt = 1 / math.sqrt(math.factorial(self.N))
        for p, sg in zip(self.perms, self.signs):
            key = occ[:, list(p)] @ self.w
            r = np.searchsorted(self.keys, key)
            assert np.all(self.keys[r] == key)
            rows.append(r); cols.append(np.arange(sector.dim)); vals.append(np.full(sector.dim, sg * wgt))
        return sp.csr_matrix((np.concatenate(vals).astype(complex), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.D, sector.dim))

    def set_isometry(self, sector):
        self.Q = self.isometry(sector)
        self.QH = self.Q.conj().T.tocsr()
        return self.Q

    # -- product formula --------------------------------------------------------
    def apply_seq(self, seq, dt, v):
        for it in seq:
            if it[0] == "K":
                for r in range(self.N):
                    v = self.apply_regs("K", it[1] * dt, v, (r,))
            else:
                v = self.apply_regs("P", it[2] * dt, v, it[1])
        return v

    def run(self, psi, t, n_steps, order=2, cycle="none", callback=None):
        seqs = [PW.step_sequence(o, order, self.kinetic) for o in PW.pair_order_cycle(self.N, cycle)]
        v = psi
        dt = t / n_steps
        for k in range(n_steps):
            v = self.apply_seq(seqs[k % len(seqs)], dt, v)
            if callback is not None:
                callback(k + 1, (k + 1) * dt, v)
        return v


def validate():
    """SectorPW == PairwiseProduct restricted to the sector (N = 4, 5 modes)."""
    m = [(1, -1), (1, 0), (1, 1), (2, 0), (2, 1)]
    P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
    N, Z = 4, (6, 0)
    sp_ = SectorPW(m, P, N, Z, dE_tol=None)
    pw = PW.PairwiseProduct(m, P, N, dE_tol=None)
    rng = np.random.default_rng(0)
    full = np.zeros(pw.n ** N, complex)
    full[sp_.keys] = rng.normal(size=sp_.D) + 1j * rng.normal(size=sp_.D)
    full /= np.linalg.norm(full)
    a = pw.run(full, 0.9, 3, order=2, cycle="layers-cyclic")
    b = sp_.run(full[sp_.keys], 0.9, 3, order=2, cycle="layers-cyclic")
    dev = np.linalg.norm(a[sp_.keys] - b)
    out_of = np.linalg.norm(np.delete(a, sp_.keys))
    lk = abs(pw.leak(pw.to_tensor(a))[0] - sp_.leak(b)[0])
    hdev = np.linalg.norm(pw.to_vector(pw.apply_H(pw.to_tensor(full)))[sp_.keys] - sp_.apply_H(full[sp_.keys]))
    return dict(D=sp_.D, dev=float(dev), outside=float(out_of), leak_dev=float(lk), H_dev=float(hdev),
                block_dev=sp_.check_blocks())


if __name__ == "__main__":
    print(validate())
