"""Scaling of qnu.nbody.sector_H on the largest total-momentum sector.

Usage: python3 benchmarks/bench_nbody.py GRID N [N ...]   (GRID in 11, 28, 35)
Run under the memory policy, e.g.
  bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 python3 benchmarks/bench_nbody.py 11 4 5 6 7'
Prints dim, nnz/row (actual vs estimate), CSR GB, build time, peak RSS,
and the time of one H@psi and of a short expm_multiply.
"""
import resource, sys, time
import numpy as np
from scipy.sparse.linalg import expm_multiply
sys.path.insert(0, __file__.rsplit("/benchmarks", 1)[0])
from qnu import grid, hamiltonians as HM, nbody as NB

GRIDS = {"11": (3, True), "28": (3, False), "35": (5, True)}
g = sys.argv[1]; modes = grid.modes(*GRIDS[g]); P = HM.Params()
for N in map(int, sys.argv[2:]):
    Z, dim = NB.largest_sector(modes, N)
    est = NB.estimate_sector_bytes(modes, P, N, Z)
    t0 = time.perf_counter()
    H, S = NB.sector_H(modes, P, N, Z, max_bytes=3 * 2**30)
    tb = time.perf_counter() - t0
    gb = (H.data.nbytes + H.indices.nbytes + H.indptr.nbytes) / 1e9
    psi = np.random.default_rng(0).normal(size=dim) + 0j; psi /= np.linalg.norm(psi)
    t0 = time.perf_counter(); [H @ psi for _ in range(5)]; tmv = (time.perf_counter() - t0) / 5
    t0 = time.perf_counter(); phi = expm_multiply(-1j * 1.0 * H, psi); tex = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"M={len(modes)} N={N} Z={Z} dim={dim:,} nnz/row={H.nnz/dim:.1f} (est {est['nnz_per_row']:.1f}) "
          f"CSR={gb:.3f} GB (est {est['bytes']/1e9:.3f}) build={tb:.1f}s H@psi={tmv*1e3:.1f}ms "
          f"expm(t=1)={tex:.2f}s |phi|={np.linalg.norm(phi):.12f} peakRSS={rss:.2f} GB", flush=True)
