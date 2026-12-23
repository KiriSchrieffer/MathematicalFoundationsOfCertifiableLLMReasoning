"""Post hoc paired comparison on the same historical trigger lists.

No F0-selected sample enters the benchmark. The complete 3D.2 signal
trigger list of each development model is selected before looking at F0.
Wall times have no official-budget interpretation.
"""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
import gzip
import json

from ...phase3c import arithmetic as fp, checker
from ...phase3d2 import half, experiment
from . import numeric,prefix,signed,dual,verify

I=fp.ONE
J=I*I
SEEDS=(123,17194,1951)
DEPTHS=(0,8,16,24,31)
HERE=Path(__file__).parent
require=checker.require


def truncated(base,axes,rivals,k):
    """Fixed prefix cut. Remaining rounded products are interval terms only."""
    info=base.envelope(axes)
    m=info["m"]
    yy=info["y"]
    d=len(yy)
    if not 0<=k<d or d<=1:
        raise ValueError("invalid cut")

    def col(c):
        lo=hi=0
        arr=[]
        for i,((x,y),a) in enumerate(zip(yy,c,strict=True)):
            l,h=sorted((a*x,a*y))
            p,q=fp.rn(l,I)*I,fp.rn(h,I)*I
            if i<k:
                lo,hi=fp.rn(lo+p,I)*I,fp.rn(hi+q,I)*I
                continue
            if i==k:
                pre=(lo,hi)
            lo+=p
            hi+=q
            mass=max(-lo,hi)
            radius=0 if not i or mass<=I<<23 else half.half(mass)
            lo-=radius
            hi+=radius
            arr.append((p,q,half.half(max(-l,h)),radius))
        return pre,arr

    pt,tc=col(base.U[m])
    lower=[]
    for j in rivals:
        pj,jc=col(base.U[j])
        value=pt[0]-pj[1]
        for i,((a,b,x,r),(c,e,y,u)) in enumerate(zip(tc,jc,strict=True),k):
            common=min(t*(base.U[m][i]-base.U[j][i]) for t in yy[i])
            value+=max(a-e,common-x-y)-r-u
        den=info["dmin"] if value>=0 else info["dmax"]
        lower.append((value*den<<40)//(I*J))
    return tuple(lower)


def scan(seed):
    src=half.__file__
    raw=experiment.ROOT/"results"/f"signal-{seed}.json.gz"
    contents=gzip.decompress(raw.read_bytes())
    pilot=json.loads((experiment.ROOT/"results"/f"pilot-{seed}.json").read_bytes())
    require(sha256(contents).hexdigest()==pilot["policies"]["signal"]["raw_digest"],"ledger")
    data=json.loads(contents)
    jobs=[]
    for i,evidence in data["proofs"]:
        row=data["records"][i]
        require(row[3]==0 and row[7]>=-(1<<32),"wrong trigger")
        jobs.append((i,row[2],[r["rival"] for r in evidence],row[5],tuple(a["weighted"] for a in evidence)))
    w=checker.load_official(seed)
    start=perf_counter()
    old=half.Bound(w)
    t=perf_counter()-start
    gen=numeric.Numeric(w,bound=old)
    basic=numeric.Numeric(w,bound=old,mode="prefix")
    start=perf_counter()
    independent=verify.Checker(w)
    checker_s=perf_counter()-start
    methods={"H":old.prove,"prefix":basic.prove,"adaptive":gen.prove}
    rng=Random(2026122201)
    path_counts={}
    strategy_order=[*methods,*[str(n) for n in DEPTHS],"checker"]
    execs={k:[] for k in strategy_order}
    stored={}
    full=[]
    for rep in range(6):
        order=strategy_order[:]
        if rep:
            rng.shuffle(order)
        for name in order:
            start=perf_counter()
            if name in methods:
                records=[methods[name](ax,rivs) for _,ax,rivs,_,_ in jobs]
                checked=[tuple(e["weighted"] for e in entries) for entries in records]
                if name=="adaptive":
                    full=records
            elif name=="checker":
                checked=[]
                for job,proof in zip(jobs,full,strict=True):
                    require(independent.verify(job[1],job[2],proof),"kernel")
                    checked.append(tuple(e["weighted"] for e in proof))
            else:
                checked=[truncated(old,ax,rivs,int(name)) for _,ax,rivs,_,_ in jobs]
            elapsed=perf_counter()-start
            if rep==0:
                stored[name]=checked
            else:
                execs[name].append(elapsed)
                require(stored[name]==checked,"warm replay mismatch")
    require(stored["H"]==[x[-1] for x in jobs],"baseline mismatch")
    require(stored["adaptive"]==stored["checker"],"verification")
    unique={a:set() for a in strategy_order}
    totals={}
    for name,all_bounds in stored.items():
        accepted=multi=visits=0
        for b,(_,axes,rivals,count,h) in zip(all_bounds,jobs,strict=True):
            if min(b)>0:
                accepted+=1
                multi+=int(count>1)
                visits+=count
                unique[name].update(product(*axes))
        totals[name]=dict(calls=len(jobs),positive=accepted,multi=multi,visits=visits,unique=len(unique[name]),
                          median_s=median(execs[name]),wall_s=execs[name])
    # All F0 comparisons happen after freezing stored per-method output.
    for i,(_,axes,rivals,count,_) in enumerate(jobs):
        for x in product(*axes):
            scores=old.s[x[-1]]
            M=max(scores[j][tok] for j,tok in enumerate(x))
            den=0
            for j,tok in enumerate(x):
                den=fp.rn(den+fp.exp_neg(fp.rn(scores[j][tok]-M)))
            y=fp.forward(w,x)
            for name,pair in stored.items():
                for j,b in zip(rivals,pair[i],strict=True):
                    require(b*J <= ((y[max(x)]-y[j])*den<<40),"endpoint overestimate")
    base={x for row in data["records"] if row[3] for x in product(*row[2])}
    for name,items in unique.items():
        totals[name]["net_above_F4"]=len(items-base)
        totals[name]["net_new_beyond_H"]=len(items-base-unique["H"])
        totals[name]["net_lost_vs_H"]=len(unique["H"]-base-items)
    trajectories=[]
    for i,job in enumerate(jobs):
        trajectories.append(dict(index=job[0],rivals=job[2],size=job[3],outcomes={key:v[i] for key,v in stored.items()},
                                 claims=full[i]))
    return dict(seed=seed,common_setup_s=t,independent_setup_s=checker_s,source_sha=sha256(contents).hexdigest(),
                paired=totals,trajectories=trajectories)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,default=HERE/"results"/"performance.json.gz")
    args=p.parse_args()
    require(not args.out.exists(),"choose a fresh output")
    files=[Path(__file__),*(Path(m.__file__) for m in (half,experiment,fp,numeric,prefix,signed,dual,verify))]
    doc=dict(sources={f.name:sha256(f.read_bytes()).hexdigest() for f in files},
             note="Post hoc triggered local costs on fixed development ledgers, never standalone end-to-end costs.",
             runs=[])
    for seed in SEEDS:
        r=scan(seed)
        doc["runs"].append(r)
        print(seed,[(k,v["positive"],v["net_new_beyond_H"],round(v["median_s"],3))
                    for k,v in r["paired"].items()],flush=True)
    with args.out.open("xb") as f:
        f.write(gzip.compress(experiment.wire(doc),mtime=0))
