import itertools, math
from collections import defaultdict

# ----------------------------------------------------------------------
# 2D CARTESIAN momentum grid, a la Cirigliano-Sen-Yamauchi (2404.16690).
# Modes z=(zx,zy), integers, 0<|z|<=zmax. (We enumerate the FULL grid;
# CSY additionally keep only zx>0 to mimic net flux -- noted separately.)
# H_nu-nu takes a pair (p,q)->(p',q') with EXACT 3-momentum conservation
#   p+q = p'+q'                 (the delta function -- always on)
# and DYNAMICAL kinetic-energy conservation
#   |p|+|q| = |p'|+|q'|         (becomes exact as Tbar>>1; CSY impose it)
# ----------------------------------------------------------------------

def cart_modes(zmax, flux=False):
    M=[]
    for zx in range(-zmax,zmax+1):
        for zy in range(-zmax,zmax+1):
            if (zx,zy)==(0,0): continue
            if zx*zx+zy*zy>zmax*zmax: continue
            if flux and zx<=0: continue
            M.append((zx,zy))
    return M

def mag(z): return math.hypot(z[0],z[1])

def analyze_cartesian(zmax, flux=False, tol=1e-9):
    modes=cart_modes(zmax,flux)
    idx={m:i for i,m in enumerate(modes)}
    # group ordered scattering states (p,q) by total momentum Z
    byZ=defaultdict(list)
    for p in modes:
        for q in modes:
            Z=(p[0]+q[0],p[1]+q[1])
            byZ[Z].append((p,q))
    # within each Z block, transitions connect states with equal E=|p|+|q|
    n_trans=0; nonforward=0; gweights=set(); Evals=set()
    blocks_nontrivial=0
    deg_per_state=[]   # how many KE-conserving partners each state has
    for Z,states in byZ.items():
        byE=defaultdict(list)
        for (p,q) in states:
            E=mag(p)+mag(q)
            byE[round(E,6)].append((p,q))
        for E,grp in byE.items():
            Evals.add((Z,E))
            if len(grp)>1: blocks_nontrivial+=1
            for (p,q) in grp:
                partners=[s for s in grp if s!=(p,q)]
                deg_per_state.append(len(partners))
                for (pp,qq) in grp:
                    if (pp,qq)==(p,q): continue
                    n_trans+=1
                    # genuinely non-forward: p'!=p and p'!=q
                    if pp!=p and pp!=q: nonforward+=1
                    # forward-limit g-weight 1-cos(angle); full g needs angles
                    if mag(p)>0 and mag(q)>0:
                        c=(p[0]*q[0]+p[1]*q[1])/(mag(p)*mag(q))
                        gweights.add(round(1-c,6))
    return dict(nmodes=len(modes), nZblocks=len(byZ),
                n_trans_ordered=n_trans, nonforward_ordered=nonforward,
                n_KEconserving_groups=blocks_nontrivial,
                distinct_fwd_gweights=len(gweights),
                max_partners=max(deg_per_state), avg_partners=sum(deg_per_state)/len(deg_per_state))

print("="*72)
print("CARTESIAN 2D grid (full):  modes, blocks, transitions")
print("="*72)
for zmax in (3,4,5):
    r=analyze_cartesian(zmax)
    print(f" zmax={zmax}: modes={r['nmodes']:3d}  Z-blocks={r['nZblocks']:3d}  "
          f"KE-groups(>1)={r['n_KEconserving_groups']:3d}  "
          f"transitions={r['n_trans_ordered']:5d}  nonfwd={r['nonforward_ordered']:5d}")
    print(f"        distinct forward g=(1-cosθ) values={r['distinct_fwd_gweights']:3d}  "
          f"max KE-partners/state={r['max_partners']}  avg={r['avg_partners']:.2f}")
print()
print("CARTESIAN 2D grid (flux: zx>0 only, CSY net-flux setup)")
for zmax in (3,5):
    r=analyze_cartesian(zmax,flux=True)
    print(f" zmax={zmax}: modes={r['nmodes']:3d}  Z-blocks={r['nZblocks']:3d}  "
          f"nonfwd transitions={r['nonforward_ordered']:5d}  "
          f"distinct fwd-g={r['distinct_fwd_gweights']}")

# qutrit encoding cost (Cartesian, 2D): each component zx,zy in [-zmax,zmax]
def qutrits_for_range(span):  # span = number of integer values to encode
    n=1
    while 3**n < span: n+=1
    return n
print()
print("Qutrit cost, Cartesian 2D momentum register per neutrino:")
for zmax in (3,5):
    span=2*zmax+1
    nq=qutrits_for_range(span)
    print(f" zmax={zmax}: each of zx,zy in {span} values -> {nq} qutrits each -> "
          f"{2*nq} qutrits/ν (momentum) + 1 (flavor) = {2*nq+1} qutrits/ν")

print()
print("="*72)
print("GRID CLOSURE TEST: which conservation law is exactly grid-closed?")
print("="*72)
print("3-momentum conservation p+q=p'+q' is EXACT/always-on (delta function).")
print("KE conservation |p|+|q|=|p'|+|q'| is dynamical (exact as Tbar>>1).")
print("A circuit needs the grid CLOSED under the transitions it implements,")
print("else the unitary leaks out of the encoded subspace.\n")

def closure_stats(modes, tol):
    """For all ordered pairs, count how many have >=1 NON-TRIVIAL partner
    (p',q') on the grid that conserves (a) 3-momentum, (b) KE. Non-trivial
    = {p',q'} != {p,q}."""
    mom_closed=0; ke_closed=0; both=0; total=0
    mset=set(modes)
    # precompute
    for p in modes:
        for q in modes:
            total+=1
            Z=(p[0]+q[0],p[1]+q[1]); E=mag(p)+mag(q)
            has_mom=False; has_ke=False; has_both=False
            for pp in modes:
                qq=(Z[0]-pp[0],Z[1]-pp[1])
                onmom = any(abs(qq[0]-m[0])<tol and abs(qq[1]-m[1])<tol for m in [qq] ) and (min(abs(qq[0]-m[0])+abs(qq[1]-m[1]) for m in modes)<tol)
                # simpler: is qq a grid mode (within tol)?
                qq_on = any(abs(qq[0]-m[0])<tol and abs(qq[1]-m[1])<tol for m in modes)
                if qq_on:
                    if not ({pp,qq}=={p,q}): has_mom=True
                    if abs(mag(pp)+mag(qq)-E)<1e-6 and not ({pp,qq}=={p,q}):
                        has_both=True
            # KE closure: any grid pair (pp,qq) with |pp|+|qq|=E (ignore mom)
            for pp in modes:
                for qq in modes:
                    if {pp,qq}=={p,q}: continue
                    if abs(mag(pp)+mag(qq)-E)<1e-6:
                        has_ke=True; break
                if has_ke: break
            mom_closed+=has_mom; ke_closed+=has_ke; both+=has_both
    return total, mom_closed, ke_closed, both

# CARTESIAN grid (small, zmax=2)
cart=cart_modes(2)
t,mc,kc,bc=closure_stats(cart,tol=1e-9)
print(f"CARTESIAN grid zmax=2 ({len(cart)} modes), {t} ordered pairs:")
print(f"  pairs with a 3-momentum-conserving partner on-grid: {mc:4d}/{t}  ({100*mc/t:.0f}%)")
print(f"  pairs with a KE-conserving partner on-grid:          {kc:4d}/{t}  ({100*kc/t:.0f}%)")
print(f"  pairs with a partner conserving BOTH:                {bc:4d}/{t}  ({100*bc/t:.0f}%)")

# POLAR grid: rho in {1,2,3}, theta in n_theta equally-spaced angles
def polar_modes(rhos, n_theta):
    M=[]
    for r in rhos:
        for k in range(n_theta):
            th=2*math.pi*k/n_theta
            M.append((r*math.cos(th), r*math.sin(th)))
    return M

for n_theta in (6,8,12):
    pol=polar_modes([1.0,2.0,3.0], n_theta)
    t,mc,kc,bc=closure_stats(pol,tol=1e-9)
    print(f"\nPOLAR/SPHERICAL grid rho in {{1,2,3}}, {n_theta} angles "
          f"({len(pol)} modes), {t} ordered pairs:")
    print(f"  pairs with a 3-momentum-conserving partner on-grid: {mc:4d}/{t}  ({100*mc/t:.0f}%)")
    print(f"  pairs with a KE-conserving partner on-grid:          {kc:4d}/{t}  ({100*kc/t:.0f}%)")
    print(f"  pairs with a partner conserving BOTH:                {bc:4d}/{t}  ({100*bc/t:.0f}%)")
