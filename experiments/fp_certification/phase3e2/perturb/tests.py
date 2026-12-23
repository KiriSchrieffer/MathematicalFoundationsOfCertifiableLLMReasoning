"""Full small domains and true ordered perturbed logits. No mask/gap assumptions."""
from itertools import product,combinations
from collections import Counter
from pathlib import Path
from hashlib import sha256
import argparse
import psutil
import numpy as np
import json
from . import check,cover,rows
from ..fast import box
from ..pipeline import require,wire,write
from ...phase3c import arithmetic as fp
from ...phase3c.small import synthetic
from ...phase3c.checker import decode
from ...phase3d2.rebuild import _payload

I=fp.ONE
HERE=Path(__file__).resolve().parent


def interval(w,h):
    bit=_payload(abs(w))*(-1 if w<0 else 1)
    return tuple(decode(abs(bit+i))*(-1 if bit+i<0 else 1) for i in range(-h,h+1))


def scalar(w,x):
    r,s,v=fp.front(w)
    q=x[-1]
    a=[s[q][i][t] for i,t in enumerate(x)]
    weights=[fp.exp_neg(fp.rn(y-max(a))) for y in a]
    total=0
    for h in weights:total=fp.rn(total+h)
    z=fp.linear([fp.rn(p*I,total) for p in weights],[v[i][t] for i,t in enumerate(x)])
    return fp.add(fp.linear(z,w["O"]),r[q])


def point(y,w,m,h,full):
    d=len(y)
    best=d+1
    checks=0
    columns=list(zip(*w["U"],strict=True))
    choices=[[interval(x,h) for x in col] for col in columns]
    for fee in range(d+1):
        violation=False
        for selected in combinations(range(d),fee):
            L=[]
            for j,c in enumerate(columns):
                scores=[]
                for adjusted in product(*(choices[j][i] if i in selected else [u] for i,u in enumerate(c))):
                    scores.append(fp.dot(y,adjusted))
                    checks+=1
                L.append((min(scores),max(scores)))
            violation|=L[m][0]<=max(q[1] for i,q in enumerate(L) if i!=m)
        if violation:
            best=min(best,fee)
            if not full:break
    return best,checks


def reported(pop,records,decisions,k,v):
    table=np.full(v**k,len(pop)-1,np.int8)
    for q,(grid,tags) in enumerate(zip(records,decisions,strict=True)):
        step=0
        for row in grid.tolist():
            if row[-1]:label=tags[step][0];step+=1
            else:label=0
            for x in product(*box.axes(row,k,q)):
                ident=0
                for a in x:ident=ident*v+a
                require(int(table[ident])==len(pop)-1,"duplicate ID")
                table[ident]=label
        require(step==len(tags),"missed threshold")
    require(np.bincount(table,minlength=len(pop)).tolist()==pop,"histogram")
    return table.tolist()


def run_model(lib,config,h,style):
    v,k,d,_=config
    w=synthetic(*config)[0]
    if style in ("near","tie"):
        for row in w["U"]:
            row[:]=[row[0]]*v
            if style=="near":
                for i in range(v):row[i]=interval(row[i],i)[-1]
    if style=="cross":
        for i,row in enumerate(w["U"]):
            for j in range(v):row[j]=(i-j)
    rec,payload,labels=cover.generate(lib,w,h)
    blob=cover.serialize(rec,payload,labels)
    checked,wrong=check.verify(lib,w,h,blob,scalar=True,check_examples=True)
    actual=reported(checked["hist"],payload,labels,k,v)
    expected=[]
    evaluations=0
    for x in product(range(v),repeat=k):
        y=scalar(w,x)
        a,n=point(y,w,max(x),h,full=True)
        evaluations+=n
        expected.append(a)
    require(expected==actual,"threshold mismatch")
    require(np.flatnonzero(np.asarray(expected)==0).tolist()==wrong.tolist(),"wrong nominal")
    tests=0
    for variant in ("budget","omit","model","witness"):
        invalid=False
        if variant=="model":damaged=cover.serialize(dict(rec,weights="f"*64),payload,labels)
        elif variant=="omit" and any(len(a) for a in payload):
            bad=payload.copy()
            q=next(i for i,a in enumerate(bad) if len(a))
            bad[q]=bad[q][1:]
            damaged=cover.serialize(rec,bad,labels)
        elif variant in ("budget","witness") and any(labels):
            q=next(i for i,x in enumerate(labels) if x)
            aux=[list(c) for c in labels]
            fee,wit=labels[q][0]
            aux[q][0]=(fee+1,wit) if variant=="budget" else (fee,(999,0))
            damaged=cover.serialize(rec,payload,aux)
        else:continue
        try:check.verify(lib,w,h,damaged)
        except (ValueError,ArithmeticError):invalid=True
        require(invalid,"accepted a changed payload")
        tests+=1
    return dict(config=config,h=h,scenario=style,rows=d,domain=v**k,hist=checked["hist"],evaluations=evaluations,
                checks=tests,raw=sha256(blob).hexdigest(),witnesses=checked["counts"].get("witness_checks",0))


def test():
    experiments=[]
    with cover.f.build(columns=True,gate=True,standalone=True) as lib:
        for v,k,d in ((2,3,2),(2,4,3),(2,5,2),(3,3,2)):
            for h in (0,1,2):
                for style in ("normal","near","tie","cross"):
                    experiments.append(run_model(lib,(v,k,d,2),h,style))
        build=lib.meta["unit_sha256"]
    sums={k:sum(x[k] for x in experiments) for k in ("domain","evaluations","checks","witnesses")}
    sums["interior"]=sum(sum(x["hist"][1:-1]) for x in experiments)
    return dict(results=experiments,n=len(experiments),totals=sums,build=build,
         code={f:sha256((HERE/f).read_bytes()).hexdigest() for f in ("cover.py","check.py","rows.py","tests.py")})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    o=p.parse_args()
    psutil.Process().cpu_affinity([6])
    result=test()
    print(result["totals"])
    if o.save:write(HERE/"tests.json",wire(result))
    else:require((HERE/"tests.json").read_bytes()==wire(result),"outcomes changed")
