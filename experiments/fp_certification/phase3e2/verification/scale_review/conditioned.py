"""Conditional deadline ceilings compared with unrestricted orders and abstentions."""
from itertools import permutations,combinations
from math import factorial
from fractions import Fraction as F
from .deadlines import bits,flips,allowed,weight,require


def audit(m,n,bad):
    full=(1<<m)-1
    signatures=set()
    for p in permutations(range(m)):
        z=full
        for e in bad:z&=~(1<<max(p.index(x) for x in e))
        signatures.add(z)
    choices=[bits(b,m) for b in signatures]
    k=max(map(len,choices))
    deadline={t:tuple(max(p[j] for p in choices if len(p)>=t) for j in range(t)) for t in range(k+1)}
    relaxed=tuple(deadline[t][-1] for t in range(1,k+1))
    exact,partial,basic=[0]*m,[0]*m,[0]*m
    for mask in range(1<<m):
        v=bits(mask,m)
        w=sum(weight(j,n) for j in v)
        c=flips(mask,m)
        real=any(mask&s==mask for s in signatures)
        cond=len(v)<=k and allowed(v,deadline[len(v)])
        upper=allowed(v,relaxed)
        require(int(real)<=int(cond)<=int(upper),"admissibility")
        if c<=3:require(real==cond,"three cuts")
        for scheme,table in ((real,exact),(cond,partial),(upper,basic)):
            if scheme:table[c]=max(table[c],w)
    for j in range(1,m):
        for table in (exact,partial,basic):table[j]=max(table[j],table[j-1])
    H=sum((F(1,j) for j in range(1,k+1)),F(0))
    require(basic[-1]<=H*exact[min(m-1,2)],"harmonic bound")
    return dict(exact=exact,conditional=partial,basic=basic,conditional_vectors=deadline)


def run():
    total=0
    for n in (2,3,4):
        for m in range(1,5):
            edges=[c for d in range(1,min(m,n)+1) for c in combinations(range(m),d)]
            for z in range(1<<len(edges)):
                bad=[e for i,e in enumerate(edges) if z>>i&1]
                audit(m,n,bad)
                total+=1
    g=audit(4,3,[(0,),(1,),(0,2,3),(1,2,3)])
    h=audit(6,2,[(0,1),(0,2),(1,3),(2,3),(4,5)])
    require(g["exact"][3]==19 and g["basic"][3]==20,"strict refinement")
    require(h["exact"][4]==13 and h["conditional"][4]==14,"sharpness")
    return dict(families=total,three_cut=g,four_cut=h)


if __name__=="__main__":
    import json
    from pathlib import Path
    doc=json.dumps(run(),indent=2)+"\n"
    path=Path(__file__).with_name("conditioned.json")
    if path.exists():require(path.read_text(encoding="utf8")==doc,"drift")
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(doc)
    print(doc)
