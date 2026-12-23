"""Read-only aggregation of the two original binary strategies and their certified variants."""
from pathlib import Path
from collections import Counter
from statistics import median
import argparse
import json
import gzip
import numpy as np
import psutil
from .bench import V,B,RUNS,HERE,digest,wire,write,require
from ..scripts.rollup import csv_bytes


def read(p):return json.loads(p.read_bytes())


def collect(folder,panel,seed):
    before=read(folder/"seal.json")
    after=read(folder/"verified.json")
    check=read(folder/"checked.json")
    require(check["seal"]==digest(folder/"seal.json") and
           check["replay"]==digest(folder/"verified.json") and after["archive"]==before["identity"]
           and not check["false_accept"],"receipt drift")
    strict=64**4-check["nonpositive"]
    row=dict(panel=panel,seed=seed,domain=64**4,strict=strict,prior=after["prior"],
             generate_setup_s=before["initial_s"],verify_setup_s=after["rebuild_s"])
    for key in RUNS:
        saved=before["arms"][key]
        actual=after["arms"][key]
        tally=actual["costs"]
        require((folder/(key+".gz")).stat().st_size==saved["bytes"],"serialization size")
        for label in ("H_calls","nodes","cuts","options","members"):
            row[key+"_"+label]=tally[label]
        for label in ("retire","finish","rescue"):
            row[key+"_"+label]=actual["corrections"].get(label,0)
        row[key+"_bytes"]=saved["bytes"]
        row[key+"_select_s"]=sum(sum(e["timing"].get(h,0.) for h in ("test_prune","test_rescue"))
                                 for e in saved["levels"])
        row[key+"_generate_s"]=saved["solve"]
        row[key+"_persist_s"]=saved["write"]
        for item in ("load","replay","credit","repeat","comparisons"):
            row[key+"_"+item+"_s"]=actual["elapsed"][item]
        row[key+"_charged_s"]=sum(row[key+"_"+h+"_s"] for h in ("generate","persist","load","replay","repeat"))
        for j,criterion in enumerate(("F4","H")):
            stem=key+"_"+criterion
            out=actual["profile"][j]
            gain=actual["difference"][criterion]
            for k in ("gain","multi","earlier","accelerated"):row[stem+"_"+k]=gain[k]
            row[stem+"_total"]=row["prior"]+out["accepted"]
            require(row[stem+"_total"]<=strict and gain["after"]==out["accepted"] and
                    gain["before"]+gain["gain"]==gain["after"],"bounds")
            for stop,inside in zip((0,256,2048,8192,16384,32768),out["charged"],strict=True):
                row[stem+"_b"+str(stop)]=row["prior"]+inside
    for baseline in B:
        for variant in V[1:]:
            x=baseline+"_vanilla"
            y=baseline+"_"+variant
            require(row[x+"_H_calls"]==row[y+"_H_calls"],"H opportunities changed")
            for unit in ("nodes","cuts","members"):
                require(row[y+"_"+unit]<=row[x+"_"+unit] and
                        (variant=="prune" or row[y+"_"+unit]==row[x+"_"+unit]),"excess charge")
            for criterion in ("F4","H"):
                require(row[y+"_"+criterion+"_total"]>=row[x+"_"+criterion+"_total"],
                        "dropped certificates")
    for version,c in check["overlap"].items():
        for key,val in c.items():row[version+"_"+key]=val
    return row


def aggregate(rows):
    totals={k:sum(x[k] for x in rows) for k in rows[0] if not k.endswith("_s") and k not in ("panel","seed")}
    med={k:median(x[k] for x in rows) for k in rows[0] if k.endswith("_s")}
    summary={}
    for base in B:
        x=base+"_vanilla"
        for version in V[1:]:
            y=base+"_"+version
            obj={}
            for k in ("F4","H"):
                key=y+"_"+k
                before=totals["strict"]-totals[x+"_"+k+"_total"]
                gain=totals[key+"_gain"]
                obj[k]=dict(added=gain,multi=totals[key+"_multi"],earlier=totals[key+"_earlier"],
                     faster_order=totals[key+"_accelerated"],before=before,missed=before-gain,
                     wins=sum(r[key+"_gain"]>0 for r in rows),pp=100*gain/totals["domain"])
            for label in ("members","options","nodes","cuts","bytes","H_calls"):
                obj[label]=dict(before=totals[x+"_"+label],after=totals[y+"_"+label])
            for label in ("charged","with_setup"):
                ratios=[]
                for r in rows:
                    shared=r["generate_setup_s"]+r["verify_setup_s"] if label=="with_setup" else 0.
                    ratios.append((shared+r[y+"_charged_s"])/(shared+r[x+"_charged_s"]))
                obj[label]=dict(ratio=median(ratios),wins=sum(r<1 for r in ratios),saved20=sum(r<=.8 for r in ratios))
            summary[y]=obj
    return dict(n=len(rows),totals=totals,medians=med,changes=summary)


def run(new,save):
    psutil.Process().cpu_affinity([16])
    rows=[]
    if new:
        from ..information import supplement
        folder=supplement.OUT
        spec=supplement.verify()
        closed=read(folder/"inventory.json")
        require([v[0] for v in closed]==[a["seed"] for a in spec["queue"]["ordered"]],"roster")
        for seed,checksum in closed:
            group=folder/str(seed)
            require(checksum==digest(group/"closed.json"),"receipt")
            details=read(group/"closed.json")["files"]
            require(all(digest(group/item)==k for item,k in details.items() if item.startswith("guard/")),
                    "changed guard proof")
            rows.append(collect(group/"guard","additional",seed))
    else:
        from .bench import plan
        folder=HERE/"history_v1"
        require(wire(plan())==(folder/"plan.json").read_bytes(),"historical plan")
        closed=read(folder/"receipts.json")
        require(len(closed)==183,"incomplete panel")
        for cohort,seed,checksum in closed:
            group=folder/cohort/str(seed)
            require(digest(group/"done.json")==checksum and
                    read(group/"done.json")["checked"]==digest(group/"checked.json"),"receipt")
            rows.append(collect(group,cohort,seed))
    summary={"all":aggregate(rows)}
    if not new:
        summary.update({p:aggregate([x for x in rows if x["panel"]==p]) for p in ("official","prospective")})
    for key,raw in (("guards.csv",csv_bytes(rows)),("guards.json",wire(summary))):
        if save:write(folder/key,raw)
        else:require((folder/key).read_bytes()==raw,"summary changed")
    print(summary["all"]["changes"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--new",action="store_true")
    p.add_argument("--save",action="store_true")
    x=p.parse_args()
    run(x.new,x.save)
