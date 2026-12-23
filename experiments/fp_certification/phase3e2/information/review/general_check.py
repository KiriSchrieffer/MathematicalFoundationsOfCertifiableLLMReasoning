"""Exhaustive path optima and worst tie choices using integer residual counts only."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement
from math import prod
from pathlib import Path
import json
from random import Random


def require(condition,why):
    if not condition:raise ValueError(why)


def canonical(ns):
    return tuple(sorted(n for n in ns if n>1))


def table(L):
    require(type(L) is int and L>=2,"invalid permission")

    @lru_cache(None)
    def curves(ns):
        if not ns:return ((1,),(1,),(1,))
        total=prod(ns)
        options={}
        for i,x in enumerate(ns):
            if i and ns[i-1]==x:continue
            child=canonical((*ns[:i],(x-1)//L+1,*ns[i+1:]))
            options[x]=curves(child)
        # The optimum is free to pick different first axes at every horizon.
        opt=(total,*(min(v) for v in zip(*(z[0] for z in options.values()),strict=True)))
        smallest=min(z[0][0] for z in options.values())
        first=[x for x,z in options.items() if z[0][0]==smallest]
        edge=L*(L-1)+1
        corrected=([edge] if edge in options and smallest*(L*L+1)>total*(L+1) else first)
        # Evaluate the pessimal tie decision for every stopping horizon separately.
        greedy=(total,*(max(v) for v in zip(*(options[x][1] for x in first),strict=True)))
        adjusted=(total,*(max(v) for v in zip(*(options[x][2] for x in corrected),strict=True)))
        return opt,greedy,adjusted
    return curves


def bounds(L):
    target=F(1,L*(L*L+1))
    greedy=target if L==2 else F(L-2,L*(L-1)*(L*L-2*L+2))
    return target,greedy


def test(curves,L,ns):
    opt,old,new=curves(canonical(ns))
    n=prod(ns)
    target,greedy=bounds(L)
    for c,loss in ((old,greedy),(new,target)):
        require(len(c)==len(opt) and c[0]==opt[0]==n and c[-1]==opt[-1]==1,"endpoints")
        for j,(actual,minimal) in enumerate(zip(c,opt,strict=True)):
            require(minimal<=actual and
                    (actual-minimal)*loss.denominator<=(n-minimal)*loss.numerator,
                    (L,ns,j,c,opt,loss))
    require(all(x-y>=y-z for x,y,z in zip(opt,opt[1:],opt[2:])),"nonconvex loss")
    return len(opt)


def sharp(L):
    curves=table(L)
    k=L**2-L+1
    first=(k,L**2+1)
    target,greedy=bounds(L)
    test(curves,L,first)
    opt,old,new=curves(first)
    N=prod(first)
    require(F(new[2]-opt[2],N-opt[2])==target,"class boundary")
    require(F(L*first[1]-opt[1],N-opt[1])>target,"wrong equality branch")
    alternate=((L-1)**2+1,k)
    if L>=3:
        test(curves,L,alternate)
        opt,old,new=curves(alternate)
        N=prod(alternate)
        require(F(old[2]-opt[2],N-opt[2])==greedy,"greedy witness")
        require((old[2]>new[2])==(L>=4),"strict necessity")
    return dict(L=L,loss=str(target),ordinary=str(greedy),witness=first,
                ordinary_witness=alternate if L>=3 else first)


def discrete_checks(L):
    K=L*L-L+1
    threshold=(L+1,L*L+1)
    n=0
    # Check the entire dangerous range c<=L and largest admissible deficit.
    for c in range(1,L+1):
        for h in range(L):
            size=L*c-h
            if size<=1: continue
            n+=1
            if c*threshold[1]>size*threshold[0] and c*K<=L*size:
                require(h==c-1 and 2*c>L+1,"critical gap claim")
                require((L*size-c*K)*L*(L*L+1)<=(size-c)*K,"first-step regret")
            if c*K==size*L:
                require(size==K,"equality at P")
    # Positive remainders dominate all earlier steps. c=1 gives the tight case.
    for z in range(1,L):
        for c in (1,2,L,L+1,2*L,10**20+1):
            require(z*(L*c-z)>=(L-1)*c,"ratio monotonicity")
            n+=1
    return n


def run():
    counts=Counter()
    for L in range(2,17):
        curves=table(L)
        for d,limit in ((1,80),(2,max(40,L*L+1)),(3,17),(4,10),(5,6)):
            for ns in combinations_with_replacement(range(1,limit+1),d):
                counts["all_budgets"]+=test(curves,L,ns)
                counts["axis_arrays"]+=1
        curves.cache_clear()
    for L in range(2,129):
        counts["integer_boundaries"]+=discrete_checks(L)
    examples=[]
    for L in (*range(2,1025),2**32-1,2**32,2**32+1,10**60+3):
        row=sharp(L)
        counts["sharp_families"]+=1
        if L<9 or L>2**32:examples.append(row)
    # Non-power, mixed-scale stress, including late-horizon near-multiples.
    rng=Random(731625)
    for L in (2,3,4,5,6,7,10,13,16,31,100,257):
        curves=table(L)
        for _ in range(150):
            ns=tuple(max(1,L**rng.randint(1,7)+rng.randint(-L,L)) for _ in range(rng.randint(1,4)))
            counts["stress_budgets"]+=test(curves,L,ns)
            counts["stress_cases"]+=1
            curves.cache_clear()
    return dict(census=counts,examples=examples)


def record(name,data):
    path=Path(__file__).with_name(name)
    text=json.dumps(data,sort_keys=True,indent=2,ensure_ascii=True,allow_nan=False)+"\n"
    if path.exists():require(path.read_text(encoding="utf8")==text,"drift in "+name)
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(text)


if __name__=="__main__":
    result=run()
    record("general_check.json",result)
    print(result["census"])
