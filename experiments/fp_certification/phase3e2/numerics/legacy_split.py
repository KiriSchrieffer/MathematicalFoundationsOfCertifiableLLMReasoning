"""Post hoc separation of every old F3->F4 decision change from Phase 3E."""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json

from ...phase3c import arithmetic as fp
from ...phase3c.checker import require,load_official
from ...phase3d2.experiment import wire
from .gaps import Gaps,I


P=Path(__file__).resolve().parent
LEDGER=P.parents[1]/"phase3e"/"results"/"gain_witness.json"
NAMES=("F3","shared","F4","actual")


def paths(model,members):
    k=model.k
    branches=defaultdict(list)
    for code in members:
        x=tuple(code>>(6*p)&63 for p in (3,2,1,0))
        q=x[-1]
        m=max(x)
        scores=[k.scores[q][i][t] for i,t in enumerate(x)]
        M=max(scores)
        hs=[fp.exp_neg(fp.rn(v-M)) for v in scores]
        D=0
        for h in hs:
            D=fp.rn(D+h)
        cols=[model.slot(i,t,m) for i,t in enumerate(x)]
        numerators=[]
        for j,(a,C,alpha) in enumerate(model.direct(q,m)):
            lo=sum(h*l for h,(l,u) in zip(hs,k.ends))
            hi=sum(h*u for h,(l,u) in zip(hs,k.ends))
            B=sum(h*col[j][0] for h,col in zip(hs,cols))
            E=sum(h*col[j][1] for h,col in zip(hs,cols))
            G=B+min(lo*a,hi*a)
            R=E+C*hi
            F=B-E+min(lo*alpha,hi*alpha)
            A=B-E+alpha*(D<<k.shift)
            require(F-G+R==(hi-lo)*min(C,max(0,a)) and A>=F,"shared factor")
            numerators.append((G,R,G-R,F,A))
        branches[str(Fraction(M,I))].append((x,numerators))
    return branches,m


def score(model,den,group):
    branches,m=paths(model,group["members"])
    require(set(branches)=={a["M"] for a in group["branches"]},"M set")
    result=[]
    scores=[]
    for check in group["branches"]:
        row=branches[check["M"]]
        require(len(row)==check["size"],"branch mismatch")
        ds=[]
        for i in range(len(row[0][1])):
            j=i+int(i>=m)
            candidates=[(x,values[i]) for x,values in row]
            def best(k,mode=min):
                val=mode(v[k] for x,v in candidates)
                return val,min(x for x,v in candidates if v[k]==val)
            g,sx=best(0)
            r,ex=best(1,max)
            shared,px=best(2)
            joint,jx=best(3)
            actual,ax=best(4)
            vals=(g-r,shared,joint,actual)
            require(sorted(vals)==list(vals),"gain nesting")
            ds.append((j,vals,(sx,ex,px,jx,ax)))
        require([j for j,v,x in ds if v[0]<=0]==check["nonpositive_F3_rivals"],"rivals")
        mins=[min(v[k] for j,v,x in ds) for k in range(4)]
        scores.append(mins)
        failed=[]
        for j,v,x in ds:
            if v[0]<=0:
                failed.append(dict(j=j,values80=[(a<<80)//model.unit for a in v],
                        token_gap80=((v[1]-v[0])<<80)//model.unit,
                        factor_gap80=((v[2]-v[1])<<80)//model.unit,
                        factor_strict=v[2]>v[1],paths=x))
        result.append(dict(M=check["M"],size=len(row),failed=failed,
                           branch80=[(a<<80)//model.unit for a in mins]))
    overall=list(map(min,zip(*scores)))
    for k in (0,2):
        require(overall[k]*den==group[NAMES[k]]["numerator"]*model.unit,"old sign or value")
    return dict(overall80=[(v<<80)//model.unit for v in overall],branches=result)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    ledger=json.loads(LEDGER.read_bytes())
    seen={}
    rows=[]
    for record in ledger["models"]:
        w=load_official(record["seed"])
        require(record["cohort"]=="official","unexpected cohort")
        ctx=Gaps(w)
        for label,table in record["sections"].items():
            for group in table["gains"]:
                key=(record["seed"],tuple(sorted(group["members"])))
                if key not in seen:
                    item=score(ctx,record["unit_denominator"],group)
                    row=dict(seed=key[0],size=len(key[1]),sections=[label],weight=sha256(wire(w)).hexdigest(),**item)
                    seen[key]=row
                    rows.append(row)
                else:
                    seen[key]["sections"].append(label)
    report=dict(sources={f.name:sha256(f.read_bytes()).hexdigest()
                        for f in (Path(__file__),P/"gaps.py",LEDGER)},
                order=NAMES,path_order=("signal","penalty","shared","F4","actual"),models=rows)
    archive=P/"results"/"legacy_split.json"
    if args.write:
        with archive.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2)
    else:
        require(json.loads(archive.read_bytes())==json.loads(json.dumps(report)),"archive mismatch")
    for row in rows:
        print(row["seed"],[k/2**80 for k in row["overall80"]])
        for part in row["branches"]:
            for obs in part["failed"]:
                print(obs["j"],obs["token_gap80"]/2**80,obs["factor_gap80"]/2**80,
                      obs["factor_strict"],obs["paths"])


if __name__=="__main__":
    main()
