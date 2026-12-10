"""Counts: Z blocks, energy classes, operator-Schmidt rank of the momentum pair operator G,
lower bound on number of pair-commuting groups, twirl box sizes."""
from common import *
import time

def box(modes, keys):
    Zs = np.array([k[0] for k in keys])
    return tuple(int(Zs[:, d].max() - Zs[:, d].min() + 1) for d in range(2))

for zmax, flux in [(1, False), (2, False), (3, True), (3, False), (5, True)]:
    modes = grid.modes(zmax, flux=flux); M = len(modes)
    for dE in [None, 0.0, 0.3]:
        keys, lab = labels(modes, dE)
        G = mom_G(modes, dE)
        nblk = len(W.z_blocks(modes))
        t0 = time.time()
        s = np.linalg.svd(realign(G, M), compute_uv=False)
        sr = int((s > 1e-10 * s[0]).sum())
        rk = np.linalg.matrix_rank(G, tol=1e-9)
        print(f"M={M:3d} zmax={zmax} flux={flux} dE={dE}: Zblocks={nblk} nonnull labels={len(keys)} "
              f"rank(G)={rk} SchmidtRank={sr} (max M^2={M*M}) lowerbound groups>=SR/M={sr/M:.1f} "
              f"Zbox={box(modes, keys)} ({time.time()-t0:.1f}s)", flush=True)
