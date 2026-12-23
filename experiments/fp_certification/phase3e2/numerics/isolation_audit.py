"""Frozen-list local controls. collect() and summarize() do not read F0.

The historical command below imports a scalar reference only after all local
scores of a model have been fixed. For a fresh cohort call collect(w, ledger)
on the frozen-signal-H ledger produced by pipeline.signal_packet.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"

from ...phase3c import arithmetic as fp
from ...phase3c.checker import require
from ...phase3d2 import half,ablation
from ...phase3d2.experiment import wire
from . import controls,numeric,signed,prefix,verify,dual

HERE=Path(__file__).resolve().parent


def groups(ledger):
    rows=ledger["records"]
    jobs=ledger["proofs"]
    require([i for i,r in enumerate(rows) if not r[3] and r[7]>=-(1<<32)]==
            [i for i,c in jobs],"frozen signal triggers")
    for i,c in jobs:
        yield i,rows[i],c


def cid(x):
    return ((x[0]*64+x[1])*64+x[2])*64+x[3]


def collect(w,ledger):
    """Paired controls and credited owners, selected by archived trigger only."""
    rows=ledger["records"]
    tasks=list(groups(ledger))
    if not tasks:
        return dict(cells=[],scores={},events={})
    ctrl=controls.Controls(w)
    gen=numeric.Numeric(w,bound=ctrl.base)
    checker=verify.Checker(w,bound=ctrl.base)
    claims=[]
    order=("H","N")
    for index,row,old in tasks:
        axes=row[2]
        rivals=[d["rival"] for d in old]
        require(ctrl.base.prove(axes,rivals)==old,"H reference")
        direct=gen.prove(axes,rivals)
        full=ctrl.full.prove(axes,rivals)
        checker.verify(axes,rivals,direct)
        checker.verify(axes,rivals,full)
        results=ctrl.evaluate(axes,rivals)
        for q,base,n,f in zip(results,old,direct,full,strict=True):
            require(q["rival"]==base["rival"]==n["rival"]==f["rival"],"rival identity")
            s=q["scores"]
            require((s["H"],s["N"],s["S"],s["F"])==
                    (base["weighted"],n["weighted"],f["dual"]["weighted"],
                     (f.get("focus") or f["dual"])["weighted"]),"frozen weights")
        claims.append(dict(index=index,level=row[1],size=row[5],directions=results))
    baseline={cid(x) for r in rows if r[3] for x in product(*r[2])}
    methods=list(claims[0]["directions"][0]["scores"])
    methods.extend(["H_or_N","H_or_N_relative","mixed_or_relative","H_or_N_no_focus"])
    scores={m:Counter() for m in methods}
    seen={m:{} for m in methods}
    count=Counter()
    for unit in claims:
        idx,n=unit["index"],unit["size"]
        data=unit["directions"]
        for d in data:
            a=d["scores"]
            for key in ("H_opt","S","F"):
                count[key+"_strict_exact"]+=int(d["witnesses"][key]["strict"])
                count[key+"_strict_tick"]+=int(a[key]>a[key+"_three"])
                count[key+"_turns"]+=int(a[key]>0>=a[key+"_three"])
            for key in ("S","F"):
                count[key+"_over_zero"]+=int(a[key]>0>=a[key+"_zero"])
        accept={m:all(d["scores"][m]>0 for d in data) for m in data[0]["scores"]}
        for m,lo,hi in (("H_or_N","H","N"),("H_or_N_relative","H","N_relative"),
                        ("mixed_or_relative","H_mixed","N_relative"),
                        ("H_or_N_no_focus","H","N_no_focus")):
            accept[m]=all(max(d["scores"][lo],d["scores"][hi])>0 for d in data)
        count["calls"]+=1
        count["rivals"]+=len(data)
        suffix="multi" if n>1 else "singleton"
        code="both" if accept["H"] and accept["N"] else (
            "H_only" if accept["H"] else "N_only" if accept["N"] else "neither")
        count[suffix+"_"+code]+=1
        tokens={cid(x) for x in product(*rows[idx][2])}
        require(len(tokens)==n,"input count")
        for method,v in accept.items():
            if v:
                scores[method]["cells"]+=1
                scores[method]["cells_"+suffix]+=1
                for token in tokens-baseline:
                    seen[method].setdefault(token,(idx,unit["level"],n))
    h,N=map(seen.get,order)
    for method,data in seen.items():
        s=scores[method]
        s.update(net=len(data),net_first_multi=sum(v[2]>1 for v in data.values()),
                 more_than_H=len(data.keys()-h.keys()),lost_vs_H=len(h.keys()-data.keys()),
                 more_than_N=len(data.keys()-N.keys()),lost_vs_N=len(N.keys()-data.keys()))
    owners={}
    for token in h.keys()|N.keys():
        if token in h and token in N:
            count["net_both"]+=1
            event="H_earlier" if h[token][0]<N[token][0] else (
                "N_earlier" if h[token][0]>N[token][0] else "simultaneous")
        else:
            event="H_only" if token in h else "N_only"
        first=min((seq[token],name) for seq,name in ((h,"H"),(N,"N")) if token in seq)
        typ="multi" if first[0][2]>1 else "singleton"
        count["net_"+event]+=1
        count["first_"+event+"_"+typ]+=1
        count["first_depth_"+str(first[0][1])]+=1
        if event!="simultaneous":
            owners[str(token)]=dict(H=h.get(token),N=N.get(token),kind=event)
    return dict(cells=claims,scores=scores,events=count,ownership=owners)


def check_examples(w,ledger,packet):
    """Scalar references after decisions, separate from collect()."""
    from ... import preflight as ref
    table=fp.front(w)[1]
    exact={}
    for rec in packet["cells"]:
        axes=ledger["records"][rec["index"]][2]
        for x in product(*axes):
            if x not in exact:
                q=x[-1]
                vals=[table[q][i][t] for i,t in enumerate(x)]
                den=ref.total([ref.exp_negative(ref.rn(s-max(vals))) for s in vals])
                y=ref.forward(w,x)
                require(y==fp.forward(w,x),"F0 discrepancy")
                exact[x]=(den,y)
            D,y=exact[x]
            for d in rec["directions"]:
                gap=y[max(x)]-y[d["rival"]]
                require(max(d["scores"].values())*fp.ONE**2<=(gap*D<<40),"excess claim")
    return len(exact)


def summarize(packets):
    events=Counter()
    scores={}
    for p in packets:
        events.update(p["events"])
        for k,counts in p["scores"].items():
            scores.setdefault(k,Counter()).update(counts)
    return dict(models=len(packets),events=events,scores=scores)


def historical(panel,seed):
    from ...phase3e.worker import ROOT,read,load
    folder=ROOT/panel/str(seed)
    info=read(folder/"complete.json")
    raw=(folder/"signal.json.gz").read_bytes()
    digest=sha256(raw).hexdigest()
    require(info["files"]["signal.json.gz"]==digest,"signal identity")
    ledger=json.loads(gzip.decompress(raw))
    if ledger["proofs"]:
        w,source=load(panel,seed,folder)
        require(sha256(wire(w)).hexdigest()==ledger["model_sha256"],"model identity")
        fp.exp_neg.cache_clear()
        packet=collect(w,ledger)
        tested=check_examples(w,ledger,packet)
    else:
        require(not list(groups(ledger)),"unexpected obligation")
        packet=dict(cells=[],events={},scores={})
        tested=0
    packet.update(cohort=panel,seed=seed,ledger=digest,weight=ledger["model_sha256"],
                  examined=tested)
    return packet


def sources():
    files=[Path(__file__),*(Path(f.__file__) for f in
           (controls,numeric,signed,prefix,dual,verify,half,ablation,fp))]
    return {f.name:sha256(f.read_bytes()).hexdigest() for f in files}


def main():
    from ...phase3e.worker import frozen
    parser=ArgumentParser()
    parser.add_argument("--output",type=Path,default=HERE/"results"/"isolation.json.gz")
    args=parser.parse_args()
    require(not args.output.exists(),"choose fresh output")
    hashes=sources()
    plan=frozen()
    packets=[]
    for label in ("official","prospective"):
        for seed in plan[label]:
            packets.append(historical(label,seed))
            if len(packets)%20==0:
                print(len(packets),flush=True)
    summary={lab:summarize([p for p in packets if lab=="total" or p["cohort"]==lab])
             for lab in ("official","prospective","total")}
    doc=dict(scope="Historical signal ledger only, first owner order is record index.",
             sources=hashes,summary=summary,models=packets)
    require(hashes==sources(),"source drift")
    with args.output.open("xb") as f:
        f.write(gzip.compress(wire(doc),mtime=0))
    print(summary["total"]["events"])


if __name__=="__main__":
    main()
