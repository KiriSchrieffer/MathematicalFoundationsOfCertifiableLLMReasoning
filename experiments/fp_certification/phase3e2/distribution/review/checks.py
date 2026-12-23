"""Exhaustive, in-memory synthetic review. Does not import any production pipeline."""
import ast
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations,permutations,product
from math import comb
from pathlib import Path
import json

from .algorithms import (blocks,bounded_maximal,feasible,flips,holds,improvements,
                         isolates,local_maximal,oracle,require,signature,support)


HERE=Path(__file__).resolve().parent


def extract_rank_helpers():
    # Load only the four pure count functions. Never import the experiment drivers.
    raw=(HERE.parent/"ranks.py").read_bytes()
    source=ast.parse(raw)
    names={"inclusion","overlap","area","one_root"}
    selected=[s for s in source.body if isinstance(s,ast.FunctionDef) and s.name in names]
    require(len(selected)==4,"rank helper layout")
    module=ast.Module(body=selected,type_ignores=[])
    env={"comb":comb,"require":require}
    exec(compile(module,"<pure rank helpers>","exec"),env)
    return env,sha256(raw).hexdigest()


def family_flag(edges):
    return sum(1<<e for e in edges)


def graph_policy(policy,all_supports):
    return family_flag(e for e in all_supports if holds(policy,e))


def row_probabilities(m,n,b):
    """Integer weights for each independent draw. No model labels or margins."""
    if b==0 or m==1:return [(1,)*m]
    if b==1:
        den=4*m*n*(m-1)
        return [tuple(den-m+1 if x==y else 1 for y in range(m)) for x in range(m)]
    def prob(i,j,bias):
        row=[0]*m
        row[i]=4*n-1 if bias else 1
        row[j]=1
        return tuple(row)
    if m==2:return [prob(0,1,True),prob(1,0,True)]
    data=[]
    for a,c in combinations(range(m),2):
        if c==a+1:data.append(prob(a,c,True))
        elif (a,c)==(0,m-1):data.append(prob(c,a,True))
        else:data.append(prob(a,c,False))
    return data


def scalar(policy,weights,n):
    # Direct integer power difference for n iid low positions.
    subtotal=0
    value=0
    for x,color in zip(*policy,strict=True):
        new=subtotal+weights[x]
        if color:value+=new**n-subtotal**n
        subtotal=new
    return value


def shifts(m,n):
    """Actual full input multiplicities by support, computed without the rank formula."""
    distribution=Counter()
    for word in product(range(m),repeat=n):
        mask=0
        for a in word:mask|=1<<a
        distribution[mask]+=1
    return distribution


def support_mass(f,distribution):
    return sum(c for e,c in distribution.items() if f>>e&1)


@lru_cache(None)
def policies(m,n):
    allsets=support(m,n)
    raw=[]
    compressed={}
    for pi in permutations(range(m)):
        for colors in product(range(2),repeat=m):
            policy=(pi,colors)
            truth=graph_policy(policy,allsets)
            raw.append((policy,truth))
            if truth not in compressed or flips(compressed[truth])>flips(policy):
                compressed[truth]=policy
    return raw,compressed


def measurement(m,n,dep,count):
    raw,compressed=policies(m,n)
    omega=support(m,n)
    weights=shifts(m,n)
    ptests={b:row_probabilities(m,n,b) for b in range(3)}
    label={f:{b:[scalar(pi,w,n) for w in ptests[b]] for b in range(3)}
           for f,pi in compressed.items()}
    for policy,truth in raw:
        require(dep["area"](policy,n)==support_mass(truth,weights),"area formula")
        if n>1:
            sg=signature(m,policy)
            for e in omega:
                encoded=any(x in sg and all(x|y in sg for y in (1<<i for i in range(m)) if e&y)
                            for x in (1<<i for i in range(m)) if x&e)
                require(encoded==bool(truth>>e&1),"pair reconstruction")
                signed=sum((1 if c else -1)*(1<<idx) for idx,(x,c) in
                           enumerate(zip(*policy,strict=True)) if (1<<x)&e)
                require((signed>0)==encoded,"superincreasing representation")
    for first,x in raw:
        for second,y in raw:
            result=dep["inclusion"](first,second,n)
            require((result is None)==(not x&~y),"rank inclusion mismatch")
            if result is not None:
                witness=sum(1<<v for v in result)
                require(0<len(result)<=min(n,2) and x&~y&(1<<witness),"bad distinguishing input")
            require(dep["overlap"](first,second,n)==support_mass(x&y,weights),"overlap")
            count["raw_pairs"]+=1
    if n<2:return
    for f,p in compressed.items():
        possible=set()
        for e,_,_,q in improvements(p):
            g=graph_policy(q,omega)
            require(f!=g and not f&~g and signature(m,q)==signature(m,p)|{e},"local improvement")
            possible.add(g)
        for g,r in compressed.items():
            if f!=g and not f&~g:
                require(any(not h&~g for h in possible),"no interval edge")
                count["strict_intervals"]+=1
            for b in range(3):
                if b<2 and max(flips(p),flips(r))>b:continue
                left,right=label[f][b],label[g][b]
                require(all(x<=y for x,y in zip(left,right,strict=True))==(not f&~g),
                        "fixed measure family")
                if b==2 and f&~g:
                    require(any(16*(x-y)>=3*sum(t)**n for t,x,y in
                                zip(ptests[b],left,right,strict=True)),"uniform separating margin")
                count["measure_pairs"]+=1


def induced_core(m,bad,want):
    for T in range(1,1<<m):
        if not (isolates(T,bad)|isolates(T,want)):
            return T
    return 0


def demand(m,n,count):
    omega=support(m,n)
    _,allpol=policies(m,n)
    for labels in product((-1,0,1),repeat=len(omega)):
        bad=tuple(e for e,z in zip(omega,labels,strict=True) if z<0)
        want=tuple(e for e,z in zip(omega,labels,strict=True) if z>0)
        neg,pos=family_flag(bad),family_flag(want)
        best=min((flips(q) for mask,q in allpol.items() if not mask&neg and not pos&~mask),default=None)
        out=feasible(m,bad,want)
        require((out is None)==bool(induced_core(m,bad,want)),"core equivalence")
        require((flips(out) if out else None)==best,"minimal color blocks")
        if out is not None:
            truth=graph_policy(out,omega)
            require(not truth&neg and not pos&~truth,"retention or soundness")
        count["signed_families"]+=1
        count["joint_cores"]+=int(out is None)


def universal(m,n,count):
    raw,allpol=policies(m,n)
    omega=support(m,n)
    weights=shifts(m,n)
    collection=[(f,flips(p),support_mass(f,weights),p) for f,p in allpol.items()]
    for index,labels in enumerate(product((0,1),repeat=len(omega))):
        bad=tuple(e for e,b in zip(omega,labels,strict=True) if b)
        neg=family_flag(bad)
        sign_ok=[i for i in range(m) if 1<<i not in bad]
        fail=[i for i in range(m) if i not in sign_ok]
        A=sum(1<<i for i in sign_ok)
        Z=isolates((1<<m)-1,bad)
        d=sorted(sum(((1<<a)|(1<<v)) not in bad for v in fail) for a in sign_ok)
        caps=[i+w for i,w in enumerate(d,1)]
        cap=sum(j**n-(j-1)**n for j in caps)
        u=tuple(int(j in caps) for j in range(1,m+1))
        transitions=flips((None,u))
        admissible=[e for e in collection if not e[0]&neg]
        reached=max(z[2] for z in admissible)==cap
        # A low-support word is individually available if and only if
        # it contains an isolated element in its induced negative family.
        floor=family_flag(e for e in omega if isolates(e,bad))
        total=0
        for f,*_ in admissible:total|=f
        require(floor==total,"union of all policies")
        for b in range(m):
            valid=[t for t in admissible if t[1]<=b]
            merged=0
            for f,*_ in valid:merged|=f
            if b==0:expected=True
            elif b==1:
                expected=(A==Z or (not any(not e&~A for e in bad) and (not Z or not fail)))
            else:expected=reached and transitions<=b
            universal=merged in allpol and flips(allpol[merged])<=b
            require(universal==expected,(m,n,b,bad,"dominance criterion"))
            require(b<2 or total==merged,"two-cut union")
            if b==m-1:require(universal==reached,"full-budget equivalence")
            count["budget_cases"]+=1
            count["universal_cases"]+=int(universal)
            if m<=3 or (b>0 and (index%127==0 or len(bad)==1)):
                # Every starting function on small domains; fixed subsample otherwise.
                for f,cost,_,pol in valid:
                    out=bounded_maximal(m,bad,pol,b)
                    final=graph_policy(out,omega)
                    require(flips(out)<=b and not final&neg and not f&~final and
                            not any(final!=q and not final&~q for q,*_ in valid),
                            "not maximal under budget")
                    count["bounded_extensions"]+=1
                    if b==m-1:
                        out,called=local_maximal(pol,oracle(bad))
                        final=graph_policy(out,omega)
                        require(len(called)<=m+comb(m,2) and not final&neg and not f&~final and
                            not any(final!=q and not final&~q for q,*_ in valid),
                            "local enlargement")
                        count["local_extensions"]+=1
        count["bad_hypergraphs"]+=1


def witnesses():
    n=2
    _,allpol=policies(3,n)
    sample={}
    for label,bad in [("strict_maximal",(3,5)),("one_cut",(4,))]:
        admissible=[g for g in allpol if not g&family_flag(bad)]
        maximal=[g for g in admissible if not any(g!=h and not g&~h for h in admissible)]
        sample[label]=dict(bad=bad,maxima=sorted(support_mass(g,shifts(3,n)) for g in maximal))
    require(sample["strict_maximal"]["maxima"]==[1,4],"strict maximality")
    pos=(1,1,0)
    candidates=[p for _,_,_,p in improvements(((0,1,2),pos))]
    require(candidates and all(flips(p)==2 for p in candidates),"one-cut local obstruction")
    require(flips(((2,0,1),(0,1,1)))==1,"collective improvement")
    require(feasible(3,(1,2,4),(7,)) is None,"higher-order demand ignored")
    require(feasible(4,(1,2,12),(7,11)) is None,"conflicting triples")
    require(all(feasible(4,(1,2,12),(x,)) for x in (7,11)),"single triple")
    return sample


def run():
    dep,digest=extract_rank_helpers()
    counts=Counter()
    for n in range(1,5):
        for m in range(1,5):
            measurement(m,n,dep,counts)
            if n>=2:universal(m,n,counts)
    for m,n in ((1,2),(2,2),(3,3),(4,2)):
        demand(m,n,counts)
    return dict(scope="synthetic low-symbol signatures only",ranks_sha256=digest,
                checks=counts,examples=witnesses())


if __name__=="__main__":
    row=run()
    text=json.dumps(row,indent=2,sort_keys=True)+"\n"
    path=HERE/"checks.json"
    if path.exists():require(path.read_text(encoding="utf8")==text,"result drift")
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(text)
    print(text)
