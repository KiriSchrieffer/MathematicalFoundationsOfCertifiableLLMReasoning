"""Exhaustive and randomized challenges independent of the structural proofs."""
import argparse
from fractions import Fraction as F
from itertools import combinations, product, permutations
from math import cos,pi
from random import Random
from pathlib import Path
import json
from .ferrers import Matrix, optimum, forest_curve
from .test_ferrers import naive, compare, check_rank
from ..capacity.sequence import stream
from ..capacity.frontier import _positive


def demand(ok,message):
    if not ok:
        raise ArithmeticError(message)


def pareto(table):
    return {p:v for p,v in table.items() if not any(
        (q[0]<=p[0] and q[1]<=p[1] and p!=q and v<=w) for q,w in table.items())}


def integer_cuts():
    rng=Random(540177)
    trials=0
    allrank=0
    for word in range(1<<16):
        a=[[(word>>(4*i+j))&1 for j in range(4)] for i in range(4)]
        check_rank(a)
        allrank+=1
        try:
            mat=Matrix(a)
        except ValueError:
            continue
        trials+=1
        w=[[rng.randrange(13) for j in range(4)] for i in range(4)]
        mat=Matrix(a,w)
        observed={(p.rows,p.cols):p.value for p in mat.plans()}
        ordered=pareto(observed)
        if ordered!=naive(a,w):
            raise ArithmeticError("cut budget disagreement")
    return dict(full_binary_4x4_rank_tests=allrank,all_labelled_Ferrers_4x4_weighted=trials,seed=540177)


def lp_checks():
    rng=Random(135353)
    shapes=1000
    bank=[]
    for _ in range(shapes):
        n=rng.randrange(1,9)
        m=rng.randrange(1,9)
        degree=[rng.randrange(m+1) for i in range(n)]
        a=[[int(j<d) for j in range(m)] for d in degree]
        w=[[rng.randrange(20) for j in range(m)] for d in degree]
        mat=Matrix(a,w)
        P=mat.plans()
        # Compare all half-grid corners with integer plans. This tests the
        # LP formula, not by itself a proof that other fractions cannot win.
        turns=mat.turns
        levels=list(range(2*len(turns)+2))
        curve=[optimum(P,b).value for b in levels]
        value=[0]*len(curve)
        for select in product(range(3),repeat=len(turns)):
            cost=sum(x*(2-(i==0)-(j==m)) for x,(i,j) in zip(select,turns,strict=True))
            sig=sum(w[mat.row_order[r]][mat.col_order[c]]*min(2,sum(
                       x for x,(i,j) in zip(select,turns,strict=True) if i<=r and c<j))
                       for r in range(n) for c in range(m))
            for b in levels:
                if cost<=2*b:
                    value[b]=max(value[b],sig)
        for b,actual in enumerate(value):
            expected=2*curve[b]
            if 0<b<len(curve)-1:
                expected=max(expected,curve[b-1]+curve[b+1])
            demand(expected==actual,"half-grid LP lower construction")
        # Midpoint concavity with separate coordinate budgets.
        for _ in range(20):
            limits=[(rng.randrange(9),rng.randrange(9)) for _ in range(2)]
            (p,q),(r,s)=limits
            if (p+r)%2 or (q+s)%2:
                continue
            f=lambda x,y:optimum(P,row_budget=x,col_budget=y).value
            demand(f(p,q)+f(r,s)<=2*f((p+r)//2,(q+s)//2),"coordinate midpoint")
        bank.append(curve)
    for _ in range(3000):
        aggregate=forest_curve(rng.sample(bank,rng.randint(1,10)))
        demand(all(x+t<=y+z for x,y,z,t in zip(aggregate,aggregate[1:],aggregate[2:],aggregate[3:])),
               "two-step shape")
    return dict(seeded=135353,half_grid_shapes=shapes,combined_forests=3000)


def time_prefix():
    minimum=F(1)
    greedy=F(1)
    for masses in product(range(1,7),repeat=6):
        x0,x1,x2,y0,y1,y2=masses
        x=[x0+x1+x2,x1+x2,x2]
        y=[y0,y0+y1,y0+y1+y2]
        def union(i,j):
            i,j=sorted((i,j))
            return x[i]*y[i]+x[j]*(y[j]-y[i])
        first=max(xi*yi for xi,yi in zip(x,y))
        second=max(union(i,j) for i,j in combinations(range(3),2))
        def ratio(i,j):
            return min(F(x[i]*y[i],first),F(union(i,j),second))
        minimum=min(minimum,max(ratio(i,j) for i,j,k in permutations(range(3))))
        greedy=min(greedy,min(max(ratio(i,j) for j in range(3) if j!=i)
                     for i in range(3) if x[i]*y[i]==first))
    demand(float(minimum)>=cos(pi/7) and float(greedy)>0.85355,"three corners")
    return dict(product_cases=6**6,min_optimum=str(minimum),min_greedy=str(greedy))


def interval_greedy():
    # Every weight-1 interval family on {0,1,2,3,4}; inspect all greedy tie-breaks.
    n=5
    sets=[((1<<(j+1))-1)^((1<<i)-1) for i in range(n) for j in range(i,n)]
    minimum=F(1)
    for mask in range(1,1<<len(sets)):
        intervals=[a for j,a in enumerate(sets) if (1<<j)&mask]
        values=[sum(bool(S&interval) for interval in intervals) for S in range(1<<n)]
        states={0}
        for k in range(1,n+1):
            best=max(values[S] for S in range(1<<n) if S.bit_count()==k)
            after=set()
            for S in states:
                succ=[S|(1<<i) for i in range(n) if not (1<<i)&S]
                high=max(values[t] for t in succ)
                after.update(t for t in succ if values[t]==high)
                minimum=min(minimum,F(high,best))
            states=after
    demand(minimum==F(3,4),"greedy floor")
    return dict(interval_families=(1<<len(sets))-1,worst_ratio=str(minimum))


def chain_check():
    """For all 3x3 graphs, maximize union or disjoint packing by exhaustive rectangles."""
    tested=0
    for word in range(1<<9):
        rows=[(word>>(3*i))&7 for i in range(3)]
        # Direct brute force over all positive rectangles at each k = 1..3.
        rects={sum(y<<(3*i) for i in range(3) if (x>>i)&1)
               for x,y in product(range(1,8),repeat=2)}
        positive=[t for t in rects if (t&word)==t]
        _,lower,upper,chains=_positive(rows,None)
        lam=max((sum(bool((c[-1][0]>>j)&1) for c in chains) for j in range(3)),default=0)
        a=b={0}
        for k in range(1,4):
            a=a|{s|t for s in a for t in positive if not s&t}
            b=b|{s|t for s in b for t in positive}
            ca=max(s.bit_count() for s in a)
            cb=max(s.bit_count() for s in b)
            base=lower[min(k,len(lower)-1)]
            bound=upper[min(k,len(upper)-1)]
            demand(base<=ca<=cb<=bound and lam*base>=cb,"multichain")
        stream(rows)
        tested+=1
    return dict(all_3_by_3_masks=tested)


def run():
    return dict(rank=integer_cuts(),lp=lp_checks(),prefix=time_prefix(),
                greedy=interval_greedy(),chains=chain_check())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    out=Path(__file__).parent/"results"/"challenges.json"
    data=run()
    if args.write:
        with out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,indent=2)
    demand(data==json.loads(out.read_bytes()),"challenge changed")
    print(data)
