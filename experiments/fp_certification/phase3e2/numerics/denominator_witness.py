"""Independently replay the 24 permutations and 5 binary trees on the old census."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import gzip
import json

from ... import preflight as ref
from ...phase3c.checker import require
from ...phase3e.worker import ROOT,load

HERE=Path(__file__).parent
DATA=HERE/"results"/"denominator_states.json.gz"
I=ref.ONE


def trees(a,b,c,d):
    op=lambda x,y:ref.rn(x+y)
    return [op(op(op(a,b),c),d),op(op(a,op(b,c)),d),op(a,op(op(b,c),d)),
            op(a,op(b,op(c,d))),op(op(a,b),op(c,d))]


def witness(panel,seed,r):
    w,sha=load(panel,seed,ROOT/panel/str(seed))
    x=r["x"]
    m=max(x)
    xs=[ref.add(w["E"][t],pos) for t,pos in zip(x,w["P"])]
    q=ref.linear(xs[-1],w["Q"])
    scores=[ref.rn(ref.dot(q,ref.linear(row,w["K"]))*I,ref.sqrt_int(len(q))) for row in xs]
    h=[ref.exp_negative(ref.rn(s-max(scores))) for s in scores]
    require(h==r["h"],"incorrect weight")
    values=[ref.linear(row,w["V"]) for row in xs]
    def classify(d):
        d=F(d)
        p=[ref.rn(z*I*d.denominator,d.numerator) for z in h]
        z=ref.linear(p,values)
        y=ref.add(xs[-1],ref.linear(z,w["O"]))
        u=ref.linear(y,w["U"])
        j=max((t for t in range(len(u)) if t!=m),key=lambda t:u[t])
        return dict(den=str(d/I),prob=[str(F(t,I)) for t in p],challenger=j,
                good=str(F(u[m],I)),rival=str(F(u[j],I)),margin=str(F(u[m]-u[j],I)))
    order=trees(*h)
    outcomes=Counter(z for perm in permutations(h) for z in trees(*perm))
    low=min(r["partition"],key=lambda p:p["gap"])
    L,R=F(low["low"]),F(low["high"])
    bad=classify((L+R)/2)
    require(F(bad["margin"])==F(low["gap"],I),"worst-state check")
    return dict(panel=panel,seed=seed,weight=sha,x=x,target=m,h=[str(F(t,I)) for t in h],
                ordered=[str(F(d,I)) for d in order],
                frequency={str(F(k,I)):v for k,v in outcomes.items()},
                actual=classify(order[0]),exact_sum=classify(sum(h)),
                alternatives=[classify(d) for d in sorted(outcomes)],
                worst_real=bad,worst_representable=low["binary"])


def main():
    parser=ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    packet=json.loads(gzip.decompress(DATA.read_bytes()))
    cases=[]
    count=total=0
    for model in packet["models"]:
        for rec in model["records"]:
            modes=[trees(*x) for x in permutations(rec["h"])]
            require(len(modes)==24 and sorted(set(modes[0]))==rec["ordered"] and
                    sorted({x for m in modes for x in m})==rec["permuted"],"tree mismatch")
            count+=1
            total+=sum(map(len,modes))
            if any(t["not_strict"] for t in rec["patterns"].values()):
                cases.append(witness(model["cohort"],model["seed"],rec))
    doc=dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in
                 (Path(__file__),DATA,Path(ref.__file__))},inspected=count,
             tree_visits=total,non_strict=cases)
    path=HERE/"results"/"denominator_witness.json"
    if args.write:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(doc,f,indent=2)
    else:
        require(json.loads(path.read_bytes())==doc,"witness mismatch")
    print(count,total,len(cases),cases[0]["frequency"] if cases else {})


if __name__=="__main__":
    main()
