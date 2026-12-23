"""Exact rational checks of the finite test constructions, independent of all weights."""
from fractions import Fraction as F
from itertools import combinations
from math import comb
import json
from .algorithms import flips,holds,local_maximal,require
from .checks import HERE,policies,scalar


def minimum_gap(m,n,b,probes):
    data=[(f,pol) for f,pol in policies(m,n)[1].items() if flips(pol)<=b]
    values=[[measure(pol) for measure in probes] for _,pol in data]
    return min(max(x-y for x,y in zip(values[i],values[j],strict=True))
               for i,(f,_) in enumerate(data) for j,(g,_) in enumerate(data) if f&~g)


def direct(prob):
    require(sum(prob.values())==1 and min(prob.values())>=0,"distribution")
    return lambda pol:sum((w for support,w in prob.items() if holds(pol,support)),F(0))


def iid(prob,n):
    require(sum(prob)==1 and min(prob)>=0,"iid probabilities")
    return lambda pol:scalar(pol,prob,n)


def directions(m):
    """Balanced tournament by orienting the cyclic regular tournament of odd size."""
    limit=m if m%2 else m+1
    result=[]
    for i in range(m):
        out=[(i+j)%limit for j in range(1,1+limit//2)]
        result.append([j for j in out if j<m])
    require(sum(len(x) for x in result)==comb(m,2),"missing pair")
    require(all((a in result[b]) != (b in result[a]) for a,b in combinations(range(m),2)),
            "bad orientation")
    require(max(map(len,result))==m//2,"unbalanced")
    return result


def one(m,n,h=None):
    d=m//2
    t=min(d,n-1)
    delta=F(t,2*d+t)
    probes=[]
    for v,others in enumerate(directions(m)):
        if not others:
            probes.append(direct({1<<v:F(1)}))
        elif h is None:
            a=(1+delta)/2
            l=len(others)
            width=min(t,l)
            p={1<<v:a}
            for choice in combinations(others,width):
                p[(1<<v)+sum(1<<x for x in choice)]=(1-a)/comb(l,width)
            probes.append(direct(p))
        else:
            vector=[F(0)]*m
            vector[v]=1-h
            for j in others:vector[j]=h/len(others)
            probes.append(iid(vector,n))
    expected=delta if h is None else min(2*(1-h)**n-1,1-h**n-(1-h/d)**n)
    got=minimum_gap(m,n,1,probes)
    require(got==expected,(m,n,h,"single-cut gap",got,expected))
    return expected


def edge_assignments(m):
    if m==2:return [(0,1),(1,0)]
    return [(v,(v+1)%m) for v in range(m)]+[(a,b) for a,b in combinations(range(m),2)
                    if b>a+1 and (a,b)!=(0,m-1)]


def two(m,n):
    # Approximate the unique root by exact rational bracketing, retaining all inequalities.
    a,b=F(1,2),F(1)
    for _ in range(56):
        u=(a+b)/2
        if 3*u**n+(1-u)**n>2:b=u
        else:a=u
    family=[[],[],[],[]]
    for v,w in edge_assignments(m):
        singleton=1<<v
        pair=(1<<v)|(1<<w)
        family[0].append(direct({singleton:F(2,3),pair:F(1,3)}))
        prob=[F(0)]*m
        prob[v]=a
        prob[w]=1-a
        family[1].append(iid(prob,n))
    for v,w in combinations(range(m),2):
        family[2].append(direct({(1<<v)|(1<<w):F(1)}))
        family[3].append(iid([F(int(u in (v,w)),2) for u in range(m)],n))
    for v in range(m):
        for group in family[2:]:group.append(direct({1<<v:F(1)}))
    count=max(m,comb(m,2))
    require([len(z) for z in family]==[count,count,m+comb(m,2),m+comb(m,2)],"wrong count")
    expected=[F(1,3),min(2*a**n-1,1-a**n-(1-a)**n),F(1),1-F(1,2**(n-1))]
    for budget in {2,m-1}:
        if budget<2:continue
        for group,target in zip(family,expected,strict=True):
            got=minimum_gap(m,n,budget,group)
            require(got==target,(m,n,budget,"gap mismatch",got,target))
    return dict(n=n,lo=str(a),hi=str(b),delta_low=str(expected[1]),delta_high=str(2*b**n-1))


def lower_tests(m,n):
    labels=range(m)
    pair=[]
    for a,b in combinations(labels,2):
        rest=tuple(v for v in labels if v not in (a,b))
        X=((b,a,*rest),(0,1,*([0]*(m-2))))
        Y=((a,b,*rest),(1,0,*([1]*(m-2))))
        require(max(flips(X),flips(Y))<=2,"two-cut lower example")
        pair.append((X,Y,{a,b}))
    for X,Y,e in pair:
        for k in range(1,min(n,m)+1):
            for support in combinations(labels,k):
                code=sum(1<<v for v in support)
                expected=(1 if set(support)==e else 0 if set(support)<=e else -1)
                require(int(holds(X,code))-int(holds(Y,code))==expected,"pair lower support")
    return len(pair)


def query_bound(m):
    # All singletons on the second side are forbidden. All cross pairs are forbidden
    # except possibly one. A yes/no answer can identify just one such exception.
    a=m//2
    initial=(tuple(range(m)),(1,)*a+(0,)*(m-a))
    def none(v,pred):
        return v<a and (pred>>a)==0
    result,visited=local_maximal(initial,none)
    require(result==initial and len(visited)==a*(m-a),"black-box lower witness")
    return len(visited)


def run():
    numeric=[]
    comparisons=0
    for m in range(2,5):
        for n in range(2,5):
            lower_tests(m,n)
            row=two(m,n)
            one_general=one(m,n)
            exact_iid=one(m,n,F(1,4*m*n))
            comparisons+=1
            numeric.append(dict(m=m,one=str(one_general),one_at_rational_h=str(exact_iid),**row))
    extra=sum(lower_tests(m,4) for m in range(5,10))
    queries=sum(query_bound(m) for m in range(2,25))
    require(bool(numeric),"empty audit")
    return dict(exact_minima=numeric,larger_pairs=extra,black_box=queries,domains=comparisons)


if __name__=="__main__":
    out=run()
    text=json.dumps(out,indent=2,sort_keys=True)+"\n"
    path=HERE/"margins.json"
    if path.exists():require(path.read_text(encoding="utf8")==text,"margin drift")
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(text)
    print(out["domains"],out["larger_pairs"],out["black_box"])
