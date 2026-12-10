# Referee: claims 1-2. Own implementation, exact integer arithmetic.
import itertools, sys, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', '..'))
from qnu import arith as A
def dig(l): l%=3; return l if l<2 else -1
def carry(*ls):
    s=sum(dig(l) for l in ls); c=(s+1)//3 if s>=0 else -((-s+1)//3)
    assert s-3*c in (-1,0,1); return c
# --- claim 1: polynomial interpolation over F3 (reduced monomials) ----
def interp(f,m):
    mons=list(itertools.product(range(3),repeat=m)); pts=mons
    # inverse of tensor Vandermonde over F3: solve with brute modular gaussian
    M=[[ (int(np.prod([p[i]**e[i] for i in range(m)]))%3) for e in mons]+[f(*p)%3] for p in pts]
    n=len(mons); r=0; piv=[]
    for c in range(n):
        pr=next((i for i in range(r,len(M)) if M[i][c]%3),None)
        if pr is None: continue
        M[r],M[pr]=M[pr],M[r]; inv=1 if M[r][c]==1 else 2
        M[r]=[(v*inv)%3 for v in M[r]]
        for i in range(len(M)):
            if i!=r and M[i][c]: M[i]=[(M[i][j]-M[i][c]*M[r][j])%3 for j in range(n+1)]
        piv.append(c); r+=1
    assert r==n
    return {mons[c]:M[i][-1] for i,c in enumerate(piv) if M[i][-1]}
for m,name in ((2,'half'),(3,'full')):
    P=interp(lambda *x: carry(*x),m)
    deg=max(sum(e) for e in P)
    print(name,'carry poly (exponent tuple:coef mod 3):',P,' degree',deg)
# check claimed closed forms on all inputs
ok2=all((carry(a,b)-(-dig(a)*dig(b)*(dig(a)+dig(b))))%3==0 for a,b in itertools.product(range(3),repeat=2))
ok3=all((carry(a,b,c)-(dig(a)*dig(b)*dig(c)-(dig(a)+dig(b)+dig(c))*(dig(a)*dig(b)+dig(b)*dig(c)+dig(c)*dig(a))))%3==0 for a,b,c in itertools.product(range(3),repeat=3))
print('c2 = -ab(a+b) mod 3 on all 9:',ok2,'; c3 = abc-(a+b+c)(ab+bc+ca) mod 3 on all 27:',ok3)
# unsigned carry for comparison (levels 0..2, carry of a+b+c with c in {0,1})
Pu=interp(lambda a,b,c: (a+b+c)//3 if c<2 else 0,3)
print('note unsigned full carry poly (c restricted, c=2 set 0):',Pu)
# check agreement with arith.bt_carry
print('agree with arith.bt_carry:',all(carry(*x)==A.bt_carry(*x) for m in (2,3) for x in itertools.product(range(3),repeat=m)))
# --- claim 2: hierarchy levels, exact mod 3^K -------------------------
K=7; Q=3**K
def level(phi,n,kmax=7):
    """phi: int array shape (3,)*n, phase = 2pi*phi/Q. C_1 = Paulis up to global phase."""
    memo={}
    def key(p): p=(p-p.flat[0])%Q; return p.tobytes()
    def inlev(p,k):
        kk=(key(p),k)
        if kk in memo: return memo[kk]
        p0=(p-p.flat[0])%Q
        if k==1:
            # affine with coeffs multiple of Q/3
            r=True
            c=[p0[tuple(1 if j==i else 0 for j in range(n))] for i in range(n)]
            if any(ci%(Q//3) for ci in c): r=False
            else:
                for x in itertools.product(range(3),repeat=n):
                    if (p0[x]-sum(ci*xi for ci,xi in zip(c,x)))%Q: r=False;break
        else:
            r=all(inlev((p-np.roll(p,shift=a,axis=tuple(range(n))))%Q,k-1)
                  for a in itertools.product(range(3),repeat=n) if any(a))
        memo[kk]=r; return r
    for k in range(1,kmax+1):
        if inlev(np.asarray(phi,dtype=np.int64)%Q,k): return k
    return None
def toint(theta):  # radians -> multiple of 2pi/Q, exact check
    v=np.asarray(theta)/(2*np.pi)*Q; r=np.round(v)
    assert np.allclose(v,r,atol=1e-6),v
    return r.astype(np.int64)%Q
def fmt(th):
    t=toint(th); t=(t-t[0])%Q
    from math import gcd
    out=[]
    for v in t:
        g=gcd(int(v),Q); den=Q//g; num=int(v)//g
        if num>den//2: num-=den
        out.append('1' if v==0 else f'z{den}^{num}')
    return 'diag('+', '.join(out)+')'
cases={'CCX+1@(1,1)':(lambda a,b:1 if (a,b)==(1,1) else 0,2),
 'CCX-1@(2,2)':(lambda a,b:-1 if (a,b)==(2,2) else 0,2),
 'CCX+1@(0,0)':(lambda a,b:1 if (a,b)==(0,0) else 0,2),
 'CCX+1@(0,2)':(lambda a,b:1 if (a,b)==(0,2) else 0,2),
 'half carry':(A.bt_carry,2),'half carry primed (uncompute)':(A._carry_f_prime,2),
 'full carry':(A.bt_carry,3),'Horner t+=ab (levels)':(lambda a,b:(a*b)%3,2)}
print('\nsingle-qutrit level checks: T=diag(1,z9,z9^-1):',level(toint([0,2*np.pi/9,-2*np.pi/9]),1),
      ' P9=diag(z9^-1,1,z9):',level(toint([-2*np.pi/9,0,2*np.pi/9]),1),
      ' S-like diag(1,1,w):',level(toint([0,0,2*np.pi/3]),1),' Z:',level(toint([0,2*np.pi/3,4*np.pi/3]),1))
for name,(f,m) in cases.items():
    th=A._line_functions(f,m)
    path=A.shift_walk(list(th),m)
    ph=set(); levs=set()
    for l,t in th.items(): ph.add(fmt(t)); levs.add(level(toint(t),1))
    # whole F-conjugated diagonal phase table
    tab=toint(A._phase_table(f,m))
    print(f'{name}: lines={len(th)} walk={len(path)-1} line phases={sorted(ph)} line levels={sorted(levs)} | level(T_f)={level(tab,m+1)}')
# characterise diag(1,z9^a,z9^b): level vs a+b mod 3
print('\ndiag(1,z9^a,z9^b) level table (a,b,level,a+b mod3):')
for a in range(9):
    print(' ',[ (b,level(np.array([0,a,b])*(Q//9),1)) for b in range(9)])
