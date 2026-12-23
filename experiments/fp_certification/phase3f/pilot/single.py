"""Where does one unresolved support dominate the simultaneous width? Post-hoc only."""
from collections import Counter
from .base import OUT,wire,archive,need
from .geometry import profile
from .minimum import indexed
import sys


def loss(m,n,j,b):
    if b==0:return m**n
    if b==1:return min(m**n-(m-1)**n,j**n)
    return j**n-(j-1)**n


def run(save):
    checks=0
    for m in range(1,33):
        for n in range(1,8):
            for j in range(1,min(m,n)+1):
                cap=profile(m,n,[j])
                for b in range(m+2):
                    need(cap[min(b,m-1)]==m**n-loss(m,n,j,b),"one edge")
                    checks+=1
    exact=indexed("optimal/roots.gz")
    signs=indexed("supports/signs.gz")
    proofs=indexed("refinement/proofs.gz")
    totals={}
    cases=[]
    for key,r in exact.items():
        seed,q,m,n=key
        s=signs[key]
        row=totals.setdefault(r["shape"],Counter(all=0,width=0,true=0,positive=0,negative=0,roots=0))
        width=r["mult"]*max(u-v for u,v in zip(r["hi"],r["lo"],strict=True))
        row["all"]+=width
        if s["outer"] or len(s["inner"])!=1:continue
        j=s["inner"][0].bit_count()
        row["roots"]+=1
        row["width"]+=width
        row["negative" if r["edges"] else "positive"]+=1
        delta=r["mult"]*max(u-v for u,v in zip(r["truth"]["values"],r["lo"],strict=True))
        row["true"]+=delta
        need(width==r["mult"]*m**n and delta==(0 if r["edges"] else width),"archive phenomenon")
        for b,(lo,hi) in enumerate(zip(r["inner"]["values"],r["outer"]["values"],strict=True)):
            need(hi==m**n and hi-lo==loss(m,n,j,b),"exact gap")
        details=proofs[key]["history"]
        cases.append(dict(key=key,distinct=j,width=width,real=delta,
                    nonpositive=r["nonpositive"],history=details))
    data=dict(formula_checks=checks,groups=totals,cases=cases)
    archive(OUT/"refinement"/"single.json",wire(data),save)
    print(checks,totals)


if __name__=="__main__":run("--save" in sys.argv)
