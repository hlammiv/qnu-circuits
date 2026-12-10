# E3: accumulated leak and in-space error over t ~ 2/mu for several schemes
from lib import *
import json, sys, time
case = sys.argv[1]
if case == 'N3M11A':   N, modes, dEt = 3, grid.modes(3, True), None
elif case == 'N3M11B': N, modes, dEt = 3, grid.modes(3, True), 0.0
elif case == 'N4M5A':  N, modes, dEt = 4, [(1,-1),(1,0),(1,1),(2,0),(2,1)], None
elif case == 'N4M5B':  N, modes, dEt = 4, [(1,-1),(1,0),(1,1),(2,0),(2,1)], 0.0
P = HM.Params.csy(10.0)      # mu = 0.1, CSY two-flavour mixing
m = Model(modes, P, N, dE_tol=dEt)
midx = {z: i for i, z in enumerate(modes)}
M = len(modes)
# initial: N electron-flavour neutrinos in distinct modes (Slater determinant)
init_modes = [(1,0),(2,1),(1,-1),(2,0)][:N]
v0 = slater(m, [0*M + midx[z] for z in init_modes])
T = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0; checks = [T/4, T/2, T]
t0 = time.time(); ex = {}; w = v0.copy(); tp = 0
for tc in checks: w = m.exact(w, tc - tp); tp = tc; ex[tc] = w.copy()
print(case, 'exact done', f'{time.time()-t0:.0f}s', 'leak of exact', leak(m, ex[T]), flush=True)
pr = m.pairs
if N == 3:
    G = [(0,1,2),(1,2,0),(2,0,1)]                       # C3
else:
    G = sorted({(0,1,2,3)} | set())                      # filled below
    def gen(gens):
        S = {tuple(range(4))}; fr = list(S)
        while fr:
            g = fr.pop()
            for h in gens:
                x = tuple(h[g[i]] for i in range(4))
                if x not in S: S.add(x); fr.append(x)
        return sorted(S)
    G = gen([(1,2,0,3),(1,0,3,2)])                        # A4
Gpal = G + G[::-1]
def schedule(name, nsteps, rng):
    F, R = seq_first(pr), list(reversed(seq_first(pr))); S = seq_strang(pr)
    for k in range(nsteps):
        if name == 'first': yield F
        elif name == 'altFR': yield F if k % 2 == 0 else R
        elif name == 'strang': yield S
        elif name == 'suzuki4': yield seq_suzuki4(pr)
        elif name == 'first_twirl': yield relabel(F, G[k % len(G)])
        elif name == 'altFR_twirlpal':   # pairs of (F,R) steps form Strang(2dt); twirl those
            s = Gpal[(k//2) % len(Gpal)]; yield relabel(F if k % 2 == 0 else R, s)
        elif name == 'strang_twirlpal': yield relabel(S, Gpal[k % len(Gpal)])
        elif name == 'first_randsig': yield relabel(F, m.perms[rng.integers(len(m.perms))])
        elif name == 'strang_randsig': yield relabel(S, m.perms[rng.integers(len(m.perms))])
res = {}
names = sys.argv[4].split(",") if len(sys.argv) > 4 else ["first", "first_randsig", "first_twirl", "altFR", "altFR_twirlpal", "strang", "strang_twirlpal", "strang_randsig", "suzuki4"]
for name in names:
    for dt in (eval(sys.argv[3]) if len(sys.argv) > 3 else [0.5, 0.25, 0.125]):
        rng = np.random.default_rng(7)
        ns = int(round(T/dt)); w = v0.copy(); k = 0; row = {}
        npair = 0
        for k, seq in enumerate(schedule(name, ns, rng)):
            w = m.run(seq, dt, w); npair += sum(1 for it in seq if it[0] == 'P')
            tnow = (k+1)*dt
            if any(abs(tnow - tc) < 1e-9 for tc in checks):
                A = m.antisym(w)
                row[tnow] = dict(leak=float(np.linalg.norm(w - A)), inspace=float(np.linalg.norm(A - ex[round(tnow,6)])),
                                 total=float(np.linalg.norm(w - ex[round(tnow,6)])))
        res[f'{name}@{dt}'] = dict(rows=row, pair_factors_per_dt=npair/ns)
        print(case, f'{name:16s} dt={dt:<6} pairs/step={npair/ns:.2f} ', ' '.join(f't={t:g}: L={r["leak"]:.2e} E={r["inspace"]:.2e}' for t, r in row.items()), flush=True)
json.dump(res, open(f'e3_{case}_{T}.json', 'w'), indent=1)
