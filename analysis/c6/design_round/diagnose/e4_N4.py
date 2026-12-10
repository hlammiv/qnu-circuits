# E4: N=4 leak irreps and group-twirl cancellation, single cycle, random antisym states
from lib import *
import json, sys
modes = [(1,-1),(1,0),(1,1),(2,0),(2,1)]
P = HM.Params(mu=0.1)
m = Model(modes, P, 4)
rng = np.random.default_rng(3)
vs = [rand_antisym(m, rng) for _ in range(2)]
pr = m.pairs
def gen_group(gens):
    G = {tuple(range(4))}
    frontier = list(G)
    while frontier:
        g = frontier.pop()
        for h in gens:
            x = tuple(h[g[i]] for i in range(4))
            if x not in G: G.add(x); frontier.append(x)
    return sorted(G)
groups = {'C3': gen_group([(1,2,0,3)]), 'C4': gen_group([(1,2,3,0)]),
          'V4': gen_group([(1,0,3,2),(2,3,0,1)]), 'A4': gen_group([(1,2,0,3),(1,0,3,2)]),
          'D4': gen_group([(1,2,3,0),(3,2,1,0)]), 'S4': m.perms}
print({k: len(v) for k, v in groups.items()})
# irreps of one-step leaks
for name, seq in [('first', seq_first(pr)), ('strang', seq_strang(pr))]:
    for dt in [0.1]:
        w = m.run(seq, dt, vs[0]); l = w - m.antisym(w)
        iw = irrep_weights(m, l); t = sum(iw.values())
        print(name, 'dt', dt, 'leak', f'{np.linalg.norm(l):.3e}', 'irreps', {a: f'{b/t:.3e}' for a, b in iw.items()})
# sign-twisted group sums on leak vectors
for name, seq in [('first', seq_first(pr)), ('strang', seq_strang(pr))]:
    w = m.run(seq, 0.1, vs[0]); l = w - m.antisym(w)
    for gn, G in groups.items():
        s = sum(perm_sign(g)*m.permute(l, g) for g in G)/len(G)
        print(f'  {name}: ||avg_G sgn g g leak||/||leak|| for G={gn}: {np.linalg.norm(s)/np.linalg.norm(l):.3e}')
sys.stdout.flush()
out = {}
for sname, base, pal in [('first', seq_first(pr), False), ('strang', seq_strang(pr), False),
                         ('strang', seq_strang(pr), True)]:
    for gn in ['none', 'C4', 'V4', 'A4']:
        G = [tuple(range(4))] if gn == 'none' else groups[gn]
        sigs = G + G[::-1] if pal else G
        rows = []
        for dt in [0.2, 0.1, 0.05]:
            Lmax = 0; Emax = 0
            for v in vs:
                w = v
                for s in sigs: w = m.run(relabel(base, s), dt, w)
                ex = m.exact(v, dt*len(sigs))
                A = m.antisym(w)
                Lmax = max(Lmax, np.linalg.norm(w - A)); Emax = max(Emax, np.linalg.norm(A - ex))
            rows.append((dt, Lmax, Emax))
        r = np.array(rows)
        sl = np.polyfit(np.log(r[:,0]), np.log(r[:,1]), 1)[0]
        se = np.polyfit(np.log(r[:,0]), np.log(r[:,2]), 1)[0]
        key = f'{sname}{"_pal" if pal else ""}_{gn}(cycle {len(sigs)} steps)'
        out[key] = rows
        print(f'{key:34s}', ' '.join(f'dt={a}: L={b:.2e} E={c:.2e}' for a,b,c in rows), f'| slope leak {sl:.2f} in-space {se:.2f}', flush=True)
json.dump(out, open('e4_N4.json','w'), indent=1)
