import math
from collections import defaultdict

def mag(z): return math.hypot(z[0],z[1])

def cart_modes(zmax):
    return [(zx,zy) for zx in range(-zmax,zmax+1) for zy in range(-zmax,zmax+1)
            if (zx,zy)!=(0,0) and zx*zx+zy*zy<=zmax*zmax]

def polar_modes(rhos, n_theta, phase=0.0):
    return [(r*math.cos(2*math.pi*k/n_theta+phase), r*math.sin(2*math.pi*k/n_theta+phase))
            for r in rhos for k in range(n_theta)]

def partner_counts(modes, tol=1e-6):
    """Average number of NON-TRIVIAL on-grid partners per ordered pair (p,q),
    conserving (a) 3-momentum only, (b) KE only, (c) BOTH."""
    mom=ke=both=0; tot=0
    for i,p in enumerate(modes):
        for q in modes:
            tot+=1
            Z=(p[0]+q[0],p[1]+q[1]); E=mag(p)+mag(q); pqs={(p),(q)}
            for pp in modes:
                qq=(Z[0]-pp[0],Z[1]-pp[1])
                on=any(abs(qq[0]-m[0])<tol and abs(qq[1]-m[1])<tol for m in modes)
                trivial = ((pp==p and abs(qq[0]-q[0])<tol and abs(qq[1]-q[1])<tol) or
                           (pp==q and abs(qq[0]-p[0])<tol and abs(qq[1]-p[1])<tol))
                if on and not trivial:
                    mom+=1
                    if abs(mag(pp)+mag(qq)-E)<tol: both+=1
            for pp in modes:
                for qq in modes:
                    if (pp==p and qq==q) or (pp==q and qq==p): continue
                    if abs(mag(pp)+mag(qq)-E)<tol: ke+=1
    return tot, mom/tot, ke/tot, both/tot

print("Average number of NON-TRIVIAL on-grid scattering partners per (p,q):")
print(f"{'grid':<46}{'3-mom':>8}{'KE':>8}{'BOTH':>8}")
print("-"*70)

for zmax in (2,3):
    m=cart_modes(zmax)
    t,mo,k,b=partner_counts(m)
    print(f"{'CARTESIAN zmax='+str(zmax)+' ('+str(len(m))+' modes)':<46}{mo:>8.2f}{k:>8.1f}{b:>8.2f}")

print("-"*70)
# Generic, incommensurate radii (what a real spherical grid looks like)
for rhos,lbl in [([1.0,1.7,2.6],"{1.0,1.7,2.6}"),([1.0,1.618,2.414],"{1,φ,1+√2}")]:
    for nth in (6,8):
        m=polar_modes(rhos,nth)
        t,mo,k,b=partner_counts(m)
        print(f"{'POLAR r='+lbl+', '+str(nth)+' ang ('+str(len(m))+' modes)':<46}{mo:>8.2f}{k:>8.1f}{b:>8.2f}")
print("-"*70)
print("3-mom = vector addition closure; KE = |p|+|q| closure.")
print("Cartesian: 3-mom EXACT by integer addition (boundary-cutoff only).")
print("Polar(generic): 3-mom closure collapses to ~0 (off-grid); KE abundant.")
