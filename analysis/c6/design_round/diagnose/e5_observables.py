# E5: effect of leak on S_N-symmetric observables (flavour fraction, mode occupation)
from lib import *
import sys
case = sys.argv[1]
N = 3 if case.startswith('N3') else 4
modes = grid.modes(3, True) if N == 3 else [(1,-1),(1,0),(1,1),(2,0),(2,1)]
P = HM.Params.csy(10.0)
m = Model(modes, P, N); M = len(modes); midx = {z: i for i, z in enumerate(modes)}
v0 = slater(m, [midx[z] for z in [(1,0),(2,1),(1,-1),(2,0)][:N]])
pe = np.zeros(m.n); pe[:M] = 1                  # electron flavour projector (diag)
pocc = np.zeros(m.n); pocc[midx[(1,0)]::M] = 1  # occupation of mode (1,0), all flavours
def expv(w, d):  # <w| sum_i d_i |w> / N
    return sum(np.vdot(w, m.app1(np.diag(d).astype(complex), w, i)).real for i in range(N))/N
T = 20.0
ex = m.exact(v0, T)
oe, oo = expv(ex, pe), expv(ex, pocc)
print(case, f'exact at t={T}: <e-fraction>={oe:.6f}  <occ(1,0)>/N={oo:.6f}')
pr = m.pairs
G = [(0,1,2),(1,2,0),(2,0,1)] if N == 3 else None
Gpal = G + G[::-1] if G else None
for name in ['first', 'strang', 'strang_twirlpal']:
    if N == 4 and name == 'strang_twirlpal': continue
    for dt in [0.5, 0.25, 0.125]:
        w = v0.copy()
        for k in range(int(round(T/dt))):
            s = seq_first(pr) if name == 'first' else seq_strang(pr)
            if name == 'strang_twirlpal': s = relabel(s, Gpal[k % 6])
            w = m.run(s, dt, w)
        a = m.antisym(w); l = w - a
        de = expv(w, pe) - oe; do = expv(w, pocc) - oo
        de_in = expv(a, pe) - oe*np.vdot(a, a).real   # in-space part (unnormalised a)
        de_l = expv(l, pe)
        print(f'{name:16s} dt={dt:<6} leak={np.linalg.norm(l):.2e} leak^2={np.linalg.norm(l)**2:.2e} '
              f'| d<e>={de:+.2e} (in-space {de_in:+.2e}, leaked-part {de_l:+.2e}, norm-loss {-oe*np.linalg.norm(l)**2:+.2e}) d<occ>={do:+.2e}', flush=True)
