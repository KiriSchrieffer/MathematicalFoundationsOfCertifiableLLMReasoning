"""Independent checks for worst certified gains. Standard library except CPU pinning.
Run from the repository root with python -B <this-file>.
"""
from functools import lru_cache
from fractions import Fraction as Q
from math import prod
from collections import Counter
from pathlib import Path
from itertools import combinations_with_replacement
import json

S = {3: 1, 6: 2, 11: 4, 13: 5, 23: 9}
PATCH = {12:5, 21:9, 22:10, 25:10, 26:12, 27:12, 45:21, 46:22, 47:22}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def axis_split(n):
    return S.get(n, PATCH.get(n,n//2))


def children(a, index, k):
    other = a[:index]+a[index+1:]
    return tuple(tuple(sorted((*other,i))) if i>1 else other for i in (k,a[index]-k))


@lru_cache(maxsize=5000)
def move(a):
    """Return (guaranteed smaller child, is special, children) of the new rule."""
    if not a:
        return 0,False,()
    hard = [i for i,n in enumerate(a) if n in S]
    def score(i):
        return prod(a)//a[i]*axis_split(a[i])
    i = min(hard,key=score) if hard else max(range(len(a)),key=score)
    return score(i),bool(hard),children(a,i,axis_split(a[i]))


@lru_cache(maxsize=5000)
def actions(a):
    return sorted(set(children(a,i,k) for i,n in enumerate(a) for k in range(1,n//2+1)))


def threshold(a,r,s):
    """Binary maximum number of terminal blocks of area >=t in each root."""
    @lru_cache(None)
    def tiles(node,t):
        if prod(node)<t:
            return 0
        return max([1]+[tiles(l,t)+tiles(d,t) for l,d in actions(node) if prod(l)>=t])
    lo,hi = 0,prod(a)+1
    while lo+1<hi:
        mid = (lo+hi)//2
        if r*tiles(a,mid)>s:
            lo = mid
        else:
            hi = mid
    return lo


def play(a,r,s,bmax,mode,trace):
    """Gain recurrence. A paid cut has two one-sided outcomes and possibly a fork."""
    @lru_cache(maxsize=60000)
    def gain(forest,b):
        if not b or not any(forest):
            return 0
        if mode=="opt":
            plans = ((i,pair) for i,node in enumerate(forest)
                if (not i or forest[i-1]!=node) for pair in actions(node))
        elif mode=="base":
            i = max(range(len(forest)),key=lambda j:prod(forest[j]))
            v = forest[i]
            j = next((k for k,n in enumerate(v) if not n%2),0)
            plans = ((i,children(v,j,v[j]//2)),)
        else:
            i = max(range(len(forest)),key=lambda j:move(forest[j])[:2])
            plans = ((i,move(forest[i])[2]),)
        best = -1
        for i,(l,d) in plans:
            rest = forest[:i]+forest[i+1:]
            outcomes = [(0,(l,d))] if len(forest)<s else []
            outcomes.extend(((prod(d),(l,)),(prod(l),(d,))))
            worst = sum(map(prod,forest))
            for c,updates in outcomes:
                tail = tuple(sorted((*rest,*updates)))
                worst = min(worst,c+gain(tail,b-1))
                if worst<=best:
                    break
            best = max(best,worst)
        check(best>=0,("illegal forest",forest,b))
        return best
    values = []
    for b in range(bmax+1):
        values.append(min((r-i)*prod(a)+gain((a,)*i,b) for i in range(r+1)))
    trace["memo_states_sum"] += gain.cache_info().misses
    trace["peak_memo_each"] = max(trace["peak_memo_each"],gain.cache_info().currsize)
    gain.cache_clear()
    return values


def exact(report):
    trace=Counter()
    worst={}
    shapes=set()
    for dim in range(1,4):
        for a in combinations_with_replacement(range(2,15),dim):
            for r in range(1,4):
                if r*prod(a)<=14:
                    shapes.add((a,r,r*prod(a)))
    shapes.update([((),1,1),((),3,3),((3,3),2,7),((16,),1,5),
                   ((2,3,3),1,6),((3,5),1,7),((3,6),1,5),((3,7),1,4),
                   ((3,3,3),1,4),((11,),2,4),((13,),2,4),((23,),1,3)])
    for a,r,max_s in sorted(shapes):
        n = prod(a)
        R = r*n
        for s in range(r,max_s+1):
            end = R-r+1
            opt = play(a,r,s,end,"opt",trace)
            base = play(a,r,s,end,"base",trace)
            rule = play(a,r,s,end,"rule",trace)
            target = threshold(a,r,s)
            check(opt[s-r+1]==target,("shape threshold",a,r,s,opt,target))
            trace["first_gain"] += 1
            for b,(o,d,g) in enumerate(zip(opt,base,rule)):
                trace["curve_points"] += 1
                e = b+r-s
                if e<=0 or s==R:
                    check(o==d==g==0,("zero",a,r,s,b))
                    continue
                check(0<min(d,g)<=max(d,g)<=o<=R-s,("order",a,r,s,b))
                check(o<=e*target and (s+1)*o<=e*R,("threshold",a,r,s,b))
                for T in range(1,n+1):
                    check(o<=e*(T-1)+max(0,R-s*T),("integer",a,r,s,b,T))
                    trace["integer_thresholds"] += 1
                acc=Q(0)
                for _ in range(e):
                    acc += max(1-acc,Q(1,2))/(s+1)
                check(o<=R*acc,("growth",a,r,s,b,o,acc))
                check(3*d>=o,("base",a,r,s,b,d,o))
                if len(a)<=1 or (n&(n-1))==0:
                    check(2*d>=o,("half",a,r,s,b,d,o))
                    trace["half_special"] += 1
                check(5*g>=2*o,("rule",a,r,s,b,g,o))
                for name,z in (("base",d),("rule",g)):
                    if name not in worst or Q(z,o)<Q(worst[name]["gain"],worst[name]["opt"]):
                        worst[name]=dict(shape=a,r=r,s=s,b=b,gain=z,opt=o,ratio=str(Q(z,o)))
                trace["positive"] += 1
    report["games"]=dict(counts=dict(trace),worst=worst,shape_root_pairs=len(shapes))


def raw_enumeration(report):
    """Use actual subsets of coordinates, no symmetry reductions, to test small games."""
    trace=Counter()
    for n in range(2,8):
        root=(1<<n)-1
        for s in range(1,n+1):
            worlds = tuple(z for z in range(1,1<<n) if z.bit_count()<=s)
            @lru_cache(None)
            def rec(blocks,b):
                if not b:
                    return n-sum(z.bit_count() for z in blocks)
                best=n-sum(z.bit_count() for z in blocks)
                for i,p in enumerate(blocks):
                    if p.bit_count()<2:
                        continue
                    a=(p-1)&p
                    while a:
                        other=p^a
                        if a<other:
                            rest=blocks[:i]+blocks[i+1:]
                            possible=set()
                            for z in worlds:
                                if (z&p) and all(z&q for q in rest) and z&~(p|sum(rest))==0:
                                    possible.add(tuple(sorted(rest+tuple(q for q in (a,other) if z&q))))
                            check(possible,("no placement",p,blocks))
                            best=max(best,min(rec(q,b-1) for q in possible))
                        a=(a-1)&p
                return best
            compressed=play((n,),1,s,min(n-1,4),"opt",trace)
            for b,v in enumerate(compressed):
                check(rec((root,),b)==v,("explicit",n,s,b))
                trace["subset_points"]+=1
            trace["explicit_states"]+=rec.cache_info().currsize
            rec.cache_clear()
    report["explicit"]=dict(trace)


def local(report):
    trace=Counter()
    for n in range(2,501):
        k=axis_split(n)
        check(n<=3*k<=3*(n//2),("split",n,k))
        if n in S:
            check(not {k,n-k}.intersection(S),("regenerates",n,k))
        elif n not in (5,7):
            candidates=[j for j in range(n//2,(2*n+4)//5-1,-1) if j not in S and n-j not in S]
            check(k==max(candidates),("patch",n,k))
        trace["axis_lengths"]+=1
    # Count the roles of potentially dangerous siblings directly on sample shapes.
    for a in combinations_with_replacement(range(2,26),3):
        p,_,sons=move(a)
        for x,z in (sons,sons[::-1]):
            px,hx,_=move(x)
            pz,hz,_=move(z)
            check(max(px,pz)<=p,("order",a,x,z))
            if not hx:
                continue
            v=prod(x)
            if prod(z)<v:
                check(prod(z)*3<=2*v,("little sibling",a,x,z))
                trace["smaller_sibling"]+=1
            else:
                check(pz>=v-px and pz<=2*px,("larger sibling",a,x,z))
                trace["larger_sibling"]+=1
    report["local"]=dict(trace)


def sharp(report):
    t=[]
    q=[]
    for u in (2,7,12,53,665):
        a=(3**u).bit_length()-1
        s=3**a
        leaves=s-(1<<a)+3**u
        check(leaves>=s+1,"ternary")
        t.append(dict(a=a,u=u,ratio_ceiling_1e9=-(-(3**(u-1)*10**9)//(1<<a))))
    for u in (4,13,25,28,789):
        a=(5**u).bit_length()-1
        s=1<<a
        check(5**u>s,"P1")
        q.append(dict(a=a,u=u,ratio_ceiling_1e9=-(-(2*5**(u-1)*10**9)//s)))
    report["ternary"]=t
    report["P1"]=q


if __name__=="__main__":
    import psutil
    psutil.Process().cpu_affinity([18])
    result={}
    sharp(result)
    local(result)
    exact(result)
    raw_enumeration(result)
    payload=json.dumps(result,indent=2,sort_keys=True)
    Path(__file__).with_suffix(".json").write_text(payload+"\n",encoding="utf-8")
    print(payload)
