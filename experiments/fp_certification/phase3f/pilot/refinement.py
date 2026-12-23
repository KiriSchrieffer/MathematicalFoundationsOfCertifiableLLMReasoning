"""Weight-only residual refinement, proposed after the original short audit.

Uses no historical true labels. The actual decision rule is a deterministic
choice among currently unresolved types, followed by point evaluation from
the weight bits. Compare to the external reference only after this run.
"""
from .base import (OUT,wire,need,load,build,archive,sc,cohort,h)
from . import quotient,supports
from ...phase3c import arithmetic as fp
from ... import preflight as other
from collections import Counter,defaultdict
import sys,psutil,json,gzip


def rank_key(mask):
    return (mask.bit_count(),tuple(i for i in range(63) if (mask>>i)&1))


def refine(lib,e,solve,entries):
    weights,_,seal=load(e)
    key=e["seed"]
    basis=json.loads((OUT/"bracket"/"models"/f"{key}.json").read_bytes())
    need(basis["weights"]==seal["header"]["weights"],"bit binding")
    t=None
    for r in entries:
        q,m,n=(r[j] for j in ("q","m","n"))
        hard,soft=set(r["inner"]),set(r["outer"])
        need(soft<=hard,"support order")
        history=[]
        cache={}
        def exact(edges):
            code=tuple(sorted(edges))
            if code not in cache:
                values,states,_=solve(m,n,code)
                cache[code]=(values,states)
            return cache[code][0]
        first=exact(hard)
        relaxed=exact(soft)
        work=Counter(unstable_types=len(hard-soft),initially_open=r["labels"][2],
                     inspected_types=0,relevant_points=0,exact_points=0,
                     strict=0,wrong=0,ties=0,remaining_types=0,
                     initial_gap=int(first!=relaxed),complete_types=0)
        if first!=relaxed:
            if t is None:t=sc.prepare(lib,weights)
            z=sc.enclosure(lib,t,q)
            pts={}
            inner,outer,labels,trace=supports.scan(t,q,m,n,*[supports.terms(t,z,q,m,d)
                                                     for d in (False,True)],undecided=pts)
            need(inner==sorted(hard) and outer==sorted(soft) and r["labels"]==labels and r["trace"]==trace,
                 "residual word trace")
            need(hard-soft<=pts.keys() and sum(map(len,pts.values()))==labels[2],"unresolved types")
            work["relevant_points"]=sum(len(pts[u]) for u in hard-soft)
            for u in sorted(hard-soft,key=rank_key):
                if exact(hard)==exact(soft):break
                work["inspected_types"]+=1
                rows=[]
                for x in sorted(pts[u]):
                    logits=fp.forward(weights,x)
                    need(logits==other.forward(weights,x),"two scalar graphs")
                    rival=max((j for j in range(64) if j!=m),key=lambda j:logits[j])
                    s=int(logits[m]>logits[rival])-int(logits[m]<logits[rival])
                    rows.append([x,rival,s,h(wire(logits))])
                    work["exact_points"]+=1
                    work[{1:"strict",0:"ties",-1:"wrong"}[s]]+=1
                    if s<=0:break
                if rows[-1][2]>0:
                    need(len(rows)==len(pts[u]),"cannot drop an unchecked obstacle")
                    hard.remove(u)
                else:soft.add(u)
                history.append([u,rows])
        need(soft<=hard and exact(hard)==exact(soft),"unresolved values")
        work["remaining_types"]=len(hard-soft)
        work["complete_types"]=int(hard==soft)
        work["families_evaluated"]=len(cache)
        work["max_states"]=max(v for _,v in cache.values())
        words=[]
        optimum,_,_=solve(m,n,sorted(hard),plans=words)
        need(optimum==exact(soft) and len(words)==m,"witness list")
        yield dict(seed=key,shape=e["shape"],weights=basis["weights"],q=q,m=m,n=n,
                   signed_trace=r["trace"],history=history,initial_lower=first,initial_upper=relaxed,
                   final_lower_edges=sorted(hard),final_upper_edges=sorted(soft),
                   optimum=optimum,witnesses=words,work=dict(work))


def run(save):
    p=psutil.Process()
    p.cpu_affinity([p.cpu_affinity()[-1]])
    data=gzip.decompress((OUT/"supports"/"signs.gz").read_bytes())
    byseed=defaultdict(list)
    for row in json.loads(data):byseed[row["seed"]].append(row)
    prepared=[]
    panels=defaultdict(Counter)
    maxima=Counter()
    with build() as lib,quotient.engine() as solve:
        for e in cohort(enrollment_only=True):
            if e["seed"] not in byseed:continue
            shape=e["shape"]
            panels[shape]["models"]+=1
            touched=False
            for r in refine(lib,e,solve,byseed.pop(e["seed"])):
                prepared.append(r)
                counts=r["work"].copy()
                maxima[shape]=max(maxima[shape],counts.pop("max_states"))
                panels[shape].update(counts)
                panels[shape]["roots"]+=1
                panels[shape]["witnesses"]+=len(r["witnesses"])
                touched|=bool(counts["exact_points"])
            panels[shape]["models_requiring_points"]+=int(touched)
    need(len(prepared)==256 and not byseed,"complete")
    totals=sum(panels.values(),Counter())
    totals["max_states"]=max(maxima.values())
    for k,v in maxima.items():panels[k]["max_states"]=v
    report={"signed_source":h(data),"groups":dict(panels),"combined":dict(totals)}
    folder=OUT/"refinement"
    archive(folder/"proofs.gz",gzip.compress(wire(prepared),mtime=0),save)
    archive(folder/"summary.json",wire(report),save)
    print(totals)


if __name__=="__main__":run("--save" in sys.argv)
