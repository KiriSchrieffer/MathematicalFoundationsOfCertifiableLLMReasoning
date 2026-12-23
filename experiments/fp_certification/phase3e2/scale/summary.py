"""Aggregate immutable model-level evidence, integer counts and paired cuts."""
from pathlib import Path
import json
import gzip
import argparse
from collections import defaultdict,Counter
from statistics import median
import numpy as np
from . import bench,engine,certificate
from ..pipeline import require,write,wire
from ..scripts.restore import digest
from ..scripts.rollup import csv_bytes


def replay(folder,shape,seed,source,full):
    status=json.loads((folder/"status.json").read_bytes())
    require(status["status"]=="passed" and not status["exit"] and
            digest(folder/"audit.json")==status["audit"],"incomplete")
    r=json.loads((folder/"audit.json").read_bytes())
    require(r["shape"]==shape and r["seed"]==seed and r["header"]["source"]==source,
            "wrong case")
    for f,key in r["digests"].items():
        require(digest(folder/f)==key,"changed evidence")
    require(digest(folder/"certificate.gz")==r["bytes"]["digest"],"bad artifact")
    sealed=json.loads((folder/"seal.json").read_bytes())
    require(all(r[k]==v for k,v in sealed.items()),"post-seal change")
    costs=json.loads(gzip.decompress((folder/"budget.gz").read_bytes()))
    samples=json.loads((folder/"samples.json").read_bytes())
    require(samples["counts"]==r["sample"] and samples["counts"]["uniform"]==256,"sample tally")
    k,v,d=r["header"]["shape"]
    if full:
        w,orig=engine.weights(shape,seed)
        h=certificate.metadata(w,orig)
        hh,o,f=certificate.unpack((folder/"certificate.gz").read_bytes(),h)
        require(hh==r["header"],"wrong graph")
        rev=bench.inverse(o)
        for name,x,a,b,j,gap in samples["rows"]:
            require(bench.classify(rev,f,x)==[a,b] and max(a,b)<3 or
                    (gap>0 and bench.classify(rev,f,x)==[a,b]),"independent sample")
        for p,label in enumerate(("natural","mechanism")):
            stats,curve=certificate.stats(f[p])
            require(stats==r[label]["counts"] and curve==costs[p],"billing drift")
    data=dict(shape=shape,seed=seed,domain=v**k,full_strict=r["full"]["strict"] if k==4 else "",
              sample_strict=samples["counts"].get("strict",0),
              sample_tie=samples["counts"].get("tie",0),peak_mib=r["peaks_bytes"]/2**20,
              bytes=r["bytes"]["compressed"],total_s=r["times"]["total"],**r["times"])
    for category in ("search","check"):
        for key,val in r[category].items():data[category+"_"+key]=val
    for p,name in enumerate(("natural","mechanism")):
        tally=r[name]["counts"]
        require(tally["inputs"]==data["domain"] and costs[p]["free"]==tally["coarse_joint"],"coarse")
        for k0,x in tally.items():data[name+"_"+k0]=x
        for k0,x in r[name]["lower_bound_profile"].items():data[name+"_"+k0]=x
        for b in (0,1,8,32,128,512,2048,8192,32768,131072):
            i=min(b,costs[p]["cut_count"])
            best=costs[p]["optimal"][i]
            doub=costs[p]["even"][i]+costs[p]["odd"][i]
            require(best<=doub<=2*best,"wrong online bound")
            data[f"{name}_B{b}"]=costs[p]["free"]+best
            data[f"{name}_random2_B{b}"]=2*costs[p]["free"]+doub
    return data


def summarize(rows):
    details={}
    for shape in engine.SHAPES:
        panel=[r for r in rows if r["shape"]==shape]
        n=len(panel)
        require(n==10,"unexpected cohort")
        def vals(key):return [r[key] for r in panel]
        dom=sum(vals("domain"))
        report=dict(n=n,domain=dom)
        for prefix in ("natural","mechanism"):
            totals={key[len(prefix)+1:]:sum(vals(key)) for key in panel[0]
                    if key.startswith(prefix+"_") and not key.endswith("max_gain_ticks")}
            totals.update(joint_beat=sum(x>0 for x in vals(prefix+"_joint_gain")),
                   rank_beat=sum(x>0 for x in vals(prefix+"_unlocked")),
                   rank_at_least_0p1pp=sum(1000*r[prefix+"_unlocked"]>=r["domain"] for r in panel))
            totals["max_lift_ticks"]=max(vals(prefix+"_ranks_max_gain_ticks"))
            totals["coarse_lift_ticks"]=max(vals(prefix+"_root_max_gain_ticks"))
            report[prefix]=totals
        report["mechanism_wins"]=sum(r["mechanism_joint"]>r["natural_joint"] for r in panel)
        report["mechanism_losses"]=sum(r["mechanism_joint"]<r["natural_joint"] for r in panel)
        report["times_and_cost_medians"]={k:median(vals(k)) for k in panel[0] if
            not k.startswith(("natural_","mechanism_")) and k not in
                ("shape","seed","domain","full_strict","sample_strict","sample_tie")}
        report["sample_strict"]=sum(vals("sample_strict"))
        report["sample_tie"]=sum(vals("sample_tie"))
        if all(isinstance(x,int) for x in vals("full_strict")):
            report["full_strict"]=sum(vals("full_strict"))
        details[shape]=report
    return details


def run(save,full):
    plan=bench.design()
    require(bench.OUT.joinpath("design.json").read_bytes()==wire(plan),"design drift")
    rows=[replay(bench.OUT/name/str(seed),name,seed,digest0,full) for name,seed,digest0 in plan["ordered"]]
    stats=summarize(rows)
    for name,raw in [("models.csv",csv_bytes(rows)),("summary.json",wire(stats))]:
        f=bench.OUT/name
        if save:write(f,raw)
        else:require(f.read_bytes()==raw,"summary drift")
    for name,t in stats.items():
        print(name,t["n"],t["natural"]["rank_at_least_0p1pp"],t["mechanism_wins"],t["mechanism_losses"],
            t["natural"]["joint_beat"],t["mechanism"]["joint_beat"],t["natural"]["ranks_flips"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    p.add_argument("--full",action="store_true")
    x=p.parse_args()
    run(x.save,x.full)
