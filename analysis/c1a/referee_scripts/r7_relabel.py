# Referee: claim 7. Classical gate-level model of the BCRS (1512.03824) Carry circuit and mod-3^n ripple adder,
# then the offset relabel u = z + (3^n-1)/2 (digit-wise X^{+1}).
import itertools
def carry_gate(st,c,a,b,inv=False,log=None):
    """BCRS Fig. 'the circuit Carry' on wires (c,a,b): S00,22(a,b); b+=a; b-=c; [b==0] S01(c); SWAP(a,c); SWAP(b,a).
    Output: c-wire<-f, a-wire<-g, b-wire<-c_{i+1}."""
    def S0022():
        if (st[a],st[b]) in ((0,0),(2,2)): st[a],st[b]=2-st[a],2-st[b]
    def add_ba(s): st[b]=(st[b]+s*st[a])%3
    def sub_bc(s): st[b]=(st[b]-s*st[c])%3
    def cs01():
        if st[b]==0 and st[c] in (0,1): st[c]=1-st[c]
    def sw(x,y): st[x],st[y]=st[y],st[x]
    if not inv:
        if log is not None: log.append(st[c])
        S0022(); add_ba(1); sub_bc(1); cs01(); sw(a,c); sw(b,a)
    else:
        sw(b,a); sw(a,c); cs01(); sub_bc(-1); add_ba(-1); S0022()
def bcrs_mod_adder(A,B,n,c0=0,log=None):
    """Sec. 5.1: wires c0,a0,b0,...; 2(n-1) Carry, 2n-1 SUM, 1 ancilla."""
    st={'c0':c0}
    for i in range(n): st[f'a{i}']=A[i]; st[f'b{i}']=B[i]
    cw=lambda i: 'c0' if i==0 else f'b{i-1}'     # wire holding c_i when cell i fires
    for i in range(n-1): carry_gate(st,cw(i),f'a{i}',f'b{i}',log=log)
    # top digit: b_{n-1} += a_{n-1} + c_{n-1}
    st[f'b{n-1}']=(st[f'b{n-1}']+st[f'a{n-1}']+st[cw(n-1)])%3
    for i in range(n-2,-1,-1):
        carry_gate(st,cw(i),f'a{i}',f'b{i}',inv=True)
        st[f'b{i}']=(st[f'b{i}']+st[f'a{i}'])%3
        if i>0: st[f'b{i}']=(st[f'b{i}']+st[cw(i)])%3
    return st
def digits(x,n): return [(x//3**i)%3 for i in range(n)]
def val(st,p,n): return sum(st[f'{p}{i}']*3**i for i in range(n))
for n in (1,2,3,4,5):
    ok=True; carries=set()
    for x,y in itertools.product(range(3**n),repeat=2):
        log=[]; st=bcrs_mod_adder(digits(x,n),digits(y,n),n,log=log)
        ok&= val(st,'b',n)==(x+y)%3**n and val(st,'a',n)==x and st['c0']==0
        carries|=set(log)
    print(f'BCRS unsigned mod-3^{n} adder (classical gate-level): correct={ok}; incoming carry values seen={sorted(carries)}')
# relabel test
def bal_digits(z,n):
    out=[]
    for _ in range(n):
        r=z%3; d=r if r<2 else -1; out.append(d); z=(z-d)//3
    return out
for n in (2,3,4):
    h=(3**n-1)//2; ok=True; ok_lookup=True; carries=set(); outs={}
    for z1,z2 in itertools.product(range(-h,h+1),repeat=2):
        u1=[d+1 for d in bal_digits(z1,n)]; u2=[d+1 for d in bal_digits(z2,n)]  # X^{+1} per trit
        log=[]; st=bcrs_mod_adder(u1,u2,n,log=log); carries|=set(log)
        W=val(st,'b',n)
        ok&= W==(z1+z2+2*h)%3**n
        Zw=((W+1+h)%3**n)-h   # decode: W = Z-1 mod 3^n
        M=3**n; ok_lookup&= Zw==((z1+z2+h)%M)-h
    print(f'n={n}: relabel u=z+{h}: W = z1+z2+2h mod 3^n on all inputs: {ok}; carries seen {sorted(carries)}; '
          f'W determines wrap(Z) bijectively: {ok_lookup}')
# physics sizing: z1 2 trits, z2 3 trits, |z|<=3
ok=True; Ws=set()
for z1,z2 in itertools.product(range(-3,4),repeat=2):
    u1=[d+1 for d in bal_digits(z1,2)]+[0]; u2=[d+1 for d in bal_digits(z2,3)]
    st=bcrs_mod_adder(u1,u2,3); W=val(st,'b',3); ok&=W==z1+z2+4+13; Ws.add((z1+z2,W))
print('physics case (u1 = z1+4 on 2 trits zero-extended, u2 = z2+13): W = Z+17 exactly, no wrap:',ok, ' distinct Z->W:',len(Ws)==len({z for z,_ in Ws}))
# the 'offset output' alternative: per-column offset adder has balanced carries
cs=set()
for a,b,c in itertools.product(range(3),range(3),(-1,0,1)):
    s=a+b+c-1; cs.add((s - (s%3))//3)
print('if output must be in offset form v=Z+h, column computes u1+u2+c-1: carries take values',sorted(cs))
