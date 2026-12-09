import math, cmath, csv
from collections import defaultdict

# ======================================================================
# T6: Cartesian g-dictionary + energy-treatment partner counts.
#
# Builds, on the 2D lab-frame integer grid (CSY 2404.16690, finite volume),
# the pairwise scattering table for H_nu-nu:
#     (p,q) -> (p',q')   with EXACT 3-momentum conservation p+q=p'+q'.
# Within a fixed total-momentum block Z=p+q, every state has the same Z, so
# 3-momentum conservation is automatic -> the "bare" interaction connects the
# WHOLE Z-block. The kinetic-energy constraint |p|+|q|=|p'|+|q'| is then applied
# in one of three ways (the new task T2):
#     (i)  BARE   : no energy constraint (KE conservation emerges dynamically)
#     (ii) WINDOW : keep hops with ||p'|+|q'| - (|p|+|q|)| <= dE  (near-resonance)
#     (iii)SHELL  : exact |p'|+|q'| = |p|+|q|  (CSY H^(K), sparsest)
# We report, per treatment, the average / max number of NON-TRIVIAL (momentum-
# changing) partners per state -- the number feeding T2 -- plus the weight table.
#
# Weight:  g(p',p,q',q) = f^dag(p',q') f(p,q),   |f(p,q)|^2 = 1 - phat.qhat  (invariant).
# The MAGNITUDE |g| = sqrt((1-phat'.qhat')(1-phat.qhat)) is convention-free.
# The complex phase uses the CSY spinor convention with both momenta in the x-y
# plane (theta=pi/2, phi=atan2(zy,zx)); phases are convention-dependent in 2D and
# become physical only in 3D (task T8 / T6(vi)).  We report BOTH.
# ======================================================================

def cart_modes(zmax, flux=False):
    M=[]
    for zx in range(-zmax,zmax+1):
        for zy in range(-zmax,zmax+1):
            if (zx,zy)==(0,0): continue
            if zx*zx+zy*zy>zmax*zmax: continue
            if flux and zx<=0: continue
            M.append((zx,zy))
    return M

def mag(z):  return math.hypot(z[0],z[1])
def ang(z):  return math.atan2(z[1],z[0])                    # in-plane azimuth
def cost(p,q): return (p[0]*q[0]+p[1]*q[1])/(mag(p)*mag(q))  # phat.qhat

def ffun(p,q):
    # CSY f(p,q), momenta in x-y plane (theta=pi/2): f = (e^{-i phi_p}-e^{-i phi_q})/sqrt2
    return (cmath.exp(-1j*ang(p)) - cmath.exp(-1j*ang(q)))/math.sqrt(2.0)

def gwt(pp,p,qq,q):
    return ffun(pp,qq).conjugate()*ffun(p,q)   # g(p',p,q',q)=f^dag(p',q') f(p,q)

def gmag(pp,p,qq,q):
    return math.sqrt(max(0.0,1-cost(pp,qq))*max(0.0,1-cost(p,q)))  # invariant |g|

# ---- sanity check on the invariant |f|^2 = 1 - phat.qhat -------------------
for (p,q) in [((1,0),(0,1)),((1,2),(2,-1)),((3,0),(1,1))]:
    lhs=abs(ffun(p,q))**2; rhs=1-cost(p,q)
    assert abs(lhs-rhs)<1e-9, (p,q,lhs,rhs)

def blocks_byZ(modes):
    byZ=defaultdict(list)
    for p in modes:
        for q in modes:
            byZ[(p[0]+q[0],p[1]+q[1])].append((p,q))
    return byZ

def nontrivial(s, sp):
    # momentum-changing: final unordered pair differs from initial (excludes
    # forward p'=p and exchange p'=q, both of which leave {p,q} unchanged)
    (p,q)=s; (pp,qq)=sp
    return {pp,qq} != {p,q}

def partner_stats(modes, treatment, dE=0.0):
    byZ=blocks_byZ(modes)
    degs=[]; hops=0
    for Z,states in byZ.items():
        for s in states:
            (p,q)=s; E=mag(p)+mag(q)
            d=0
            for sp in states:
                if not nontrivial(s,sp): continue
                (pp,qq)=sp; Ep=mag(pp)+mag(qq)
                if treatment=='bare':                  ok=True
                elif treatment=='window':              ok=(abs(Ep-E)<=dE+1e-9)
                elif treatment=='shell':               ok=(abs(Ep-E)<1e-6)
                if ok: d+=1
            degs.append(d); hops+=d
    return dict(avg=sum(degs)/len(degs), mx=max(degs), hops=hops,
                nstates=len(degs), frac_active=sum(1 for d in degs if d>0)/len(degs))

# ======================================================================
print("="*74)
print("GRID IDENTITY")
print("="*74)
for zmax in (2,3,5):
    print(f" zmax={zmax}: full={len(cart_modes(zmax)):3d} modes,"
          f"  flux(zx>0)={len(cart_modes(zmax,True)):3d} modes")
G11 = cart_modes(3, True)
print(f" -> 11-mode working grid (CSY net-flux, zmax=3): {G11}")

print()
print("="*74)
print("T2 NUMBER: non-trivial (momentum-changing) partners per state")
print("           under the three energy treatments")
print("="*74)
grids = [("11-mode flux zmax=3", cart_modes(3,True)),
         ("35-mode flux zmax=5", cart_modes(5,True)),
         ("full zmax=2 (12)",    cart_modes(2)),
         ("full zmax=3 (28)",    cart_modes(3))]
hdr = f"{'grid':22s} {'bare avg/max':>14s} {'win(.1) avg':>12s} {'win(.3) avg':>12s} {'shell avg/max':>15s}"
print(hdr); print("-"*len(hdr))
for name,modes in grids:
    b  = partner_stats(modes,'bare')
    w1 = partner_stats(modes,'window',0.1)
    w3 = partner_stats(modes,'window',0.3)
    s  = partner_stats(modes,'shell')
    print(f"{name:22s} {b['avg']:6.1f}/{b['mx']:<3d}     "
          f"{w1['avg']:8.2f}     {w3['avg']:8.2f}     {s['avg']:6.2f}/{s['mx']:<3d}")
print()
print("Reading: 'bare' connects the whole Z-block (rich, refines with the grid);")
print("'shell' (exact KE) is nearly frozen (mostly forward/exchange only); the")
print("near-resonance 'window' interpolates -- the recommended T2 middle path.")

# ======================================================================
# g-dictionary on the 11-mode grid: enumerate Z-blocks and, per treatment,
# the hops with weights. Dump the SHELL and a WINDOW dictionary to CSV.
# ======================================================================
def build_dictionary(modes, treatment, dE=0.0):
    byZ=blocks_byZ(modes)
    rows=[]; gmags=set()
    for Z in sorted(byZ):
        states=byZ[Z]
        for s in states:
            (p,q)=s; E=mag(p)+mag(q)
            for sp in states:
                if not nontrivial(s,sp): continue
                (pp,qq)=sp; Ep=mag(pp)+mag(qq); dEv=Ep-E
                if treatment=='shell'  and abs(dEv)>=1e-6:      continue
                if treatment=='window' and abs(dEv)>dE+1e-9:    continue
                g=gwt(pp,p,qq,q); gm=gmag(pp,p,qq,q)
                gmags.add(round(gm,6))
                rows.append(dict(Zx=Z[0],Zy=Z[1],
                    px=p[0],py=p[1],qx=q[0],qy=q[1],
                    ppx=pp[0],ppy=pp[1],qpx=qq[0],qpy=qq[1],
                    dE=round(dEv,6), absg=round(gm,6),
                    reg=round(g.real,6), img=round(g.imag,6)))
    return rows,gmags

print()
print("="*74)
print("g-DICTIONARY on the 11-mode grid")
print("="*74)
byZ=blocks_byZ(G11)
nonempty=[Z for Z in byZ if len(byZ[Z])>1]
print(f" total-momentum blocks Z: {len(byZ)}  (with >1 state: {len(nonempty)})")
blk_sizes=sorted((len(byZ[Z]) for Z in byZ),reverse=True)
print(f" block sizes (top): {blk_sizes[:10]}   largest block has {blk_sizes[0]} states")

for treatment,dE,tag in [('shell',0.0,'exact shell'),('window',0.3,'window dE<=0.3')]:
    rows,gmags=build_dictionary(G11,treatment,dE)
    print(f"\n [{tag}] hops={len(rows):4d}   distinct |g| values={len(gmags):3d}"
          f"   (fusion factor {len(rows)/max(1,len(gmags)):.1f}x)")
    # coarse two-qutrit gate estimate: one momentum-controlled flavor Givens
    # rotation per DISTINCT weight, controls ~ ceil(log3(#states)) each.
    import math as _m
    ctrl=_m.ceil(_m.log(len(G11)**2,3))
    est = len(gmags)*(2*ctrl)     # ~2 two-qutrit gates per control (compute/uncompute)
    print(f"       coarse per-Trotter-step 2-qutrit estimate (after fusion):"
          f" ~{est} (={len(gmags)} rotations x 2x{ctrl} controls)")
    fn=f"t6_gdict_11mode_{treatment}.csv"
    with open(fn,'w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows: w.writerow(r)
    print(f"       dictionary written -> {fn}")

# a couple of explicit shell entries for inspection
print("\n Sample exact-shell hops (Z, (p,q)->(p',q'), dE, |g|, Re g, Im g):")
rows,_=build_dictionary(G11,'shell')
for r in rows[:8]:
    print(f"   Z=({r['Zx']:+d},{r['Zy']:+d})  "
          f"({r['px']:+d},{r['py']:+d})({r['qx']:+d},{r['qy']:+d}) -> "
          f"({r['ppx']:+d},{r['ppy']:+d})({r['qpx']:+d},{r['qpy']:+d})  "
          f"dE={r['dE']:+.3f} |g|={r['absg']:.3f} g={r['reg']:+.3f}{r['img']:+.3f}i")
