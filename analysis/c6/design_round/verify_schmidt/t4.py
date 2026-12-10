from nb import *
import sys
cfg = sys.argv[1]
zmax, flux, N, mu, T, dts, dE, kinscale = eval(cfg)
modes = grid.modes(zmax, flux=flux); M = len(modes); n = 3*M
P = HM.Params(mu=mu); h1 = HM.h_kin_1(modes, P).toarray()*kinscale
G, nn = Gmom(modes, dE)
h2 = pair_h(G, M, mu)
vs = labvec(modes, dE is not None); ok, sums = additive_ok(modes, nn, vs)
schemes = {'SCH': schmidt_groups(G, M, mu)}
if ok:
    L, a = find_cyclic(sums, ntries=3000); schemes['TW'] = twirl_groups(modes, vs, L, a, mu)
print(f"cfg {cfg}: M={M} groups:", {k: len(v) for k, v in schemes.items()}, flush=True)
rng = np.random.default_rng(7)
psi0 = antisym(rng.normal(size=(n,)*N) + 1j*rng.normal(size=(n,)*N), N); psi0 /= np.linalg.norm(psi0)
# non-symmetric random state for permutation covariance test
chi = rng.normal(size=(n,)*N) + 1j*rng.normal(size=(n,)*N); chi /= np.linalg.norm(chi)
t0 = time.time(); ref = exact(psi0, h1, h2, N, n, T, dt=0.1, k=30)
ref2 = exact(psi0, h1, h2, N, n, T, dt=0.1, k=25)
print(f"  ref convergence {np.linalg.norm(ref-ref2):.1e} leak(ref) {leak2(ref,N)[1]:.1e} ({time.time()-t0:.0f}s)", flush=True)
for dt in dts:
    Uk = expm(-1j*dt*h1); Up = expm(-1j*dt*h2.toarray())
    def stepP(x):
        x = ap1(x, Uk, N)
        for i, j in itertools.combinations(range(N), 2): x = ap2(x, Up, i, j, N, n)
        return x
    def mkstep(gs):
        def st(x):
            x = ap1(x, Uk, N)
            for R, Phi, c in gs: x = group_step(x, R, Phi, c, dt, N, M)
            return x
        return st
    steps = {'PAIR': stepP}; steps.update({k: mkstep(v) for k, v in schemes.items()})
    ns = int(round(T/dt))
    for name, st in steps.items():
        x = psi0.copy(); l1 = None
        for s in range(ns):
            x = st(x)
            if s == 0: l1 = leak2(x, N)[1]
        # permutation covariance on non-symmetric state, one step, cyclic perm and transposition
        pc = 0.0
        for pm in [(1, 0) + tuple(range(2, N)), tuple(range(1, N)) + (0,)]:
            pc = max(pc, np.linalg.norm(st(np.transpose(chi, pm)) - np.transpose(st(chi), pm)))
        print(f"  dt={dt:<5} {name:4s} err={np.linalg.norm(x-ref):.3e} leak2_1step={l1:.1e} leak2_T={leak2(x,N)[1]:.1e} |[U,P]|={pc:.1e} norm={np.linalg.norm(x):.12f}", flush=True)
