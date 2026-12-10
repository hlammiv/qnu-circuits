# Referee extra: cost of unsigned carries in the SAME phase-polynomial synthesis (arith.multiplexed_shift),
# exploiting BCRS don't-cares (incoming carry never 2).
import sys, itertools, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', '..'))
from qnu import arith as A
half=lambda a,b: 1 if a+b>=3 else 0
th=A._line_functions(half,2); w=A.shift_walk(list(th),2)
print('unsigned half carry [a+b>=3]: lines',len(th),'walk',len(w)-1)
best=[]
for dc in itertools.product(range(3),repeat=9):
    tab={}
    for a,b in itertools.product(range(3),repeat=2):
        for c in (0,1): tab[(a,b,c)]=1 if a+b+c>=3 else 0
        tab[(a,b,2)]=dc[3*a+b]
    f=lambda a,b,c,tab=tab: tab[(a,b,c)]
    L=A._line_functions(f,3)
    best.append((len(L),dc))
best.sort()
print('min #lines over 3^9 don\'t-care fillings:',best[0][0],' count with that min:',sum(1 for b in best if b[0]==best[0][0]))
res=[]
for nl,dc in best[:200]:
    tab={}
    for a,b in itertools.product(range(3),repeat=2):
        for c in (0,1): tab[(a,b,c)]=1 if a+b+c>=3 else 0
        tab[(a,b,2)]=dc[3*a+b]
    f=lambda a,b,c,tab=tab: tab[(a,b,c)]
    L=A._line_functions(f,3)
    if len(L)<=12:
        res.append((len(A.shift_walk(list(L),3))-1,nl,dc))
res.sort(); print('best walks among the 200 fewest-line fillings (walk, lines):',[(r[0],r[1]) for r in res[:5]])
fb=lambda a,b,c: 1 if a+b+c>=3 else 0   # c=2 -> natural
L=A._line_functions(fb,3); print('unsigned full carry without don\'t-cares (c in 0..2, carry= [a+b+c>=3], 2 if >=6):')
fn=lambda a,b,c: (a+b+c)//3
L=A._line_functions(fn,3); print('  lines',len(L))
