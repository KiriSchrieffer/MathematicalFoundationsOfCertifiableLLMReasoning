"""Summaries for the closed deployment logs. No fitting or timing selection."""
from pathlib import Path
from collections import Counter
from math import comb
from hashlib import sha256
from statistics import median
import argparse
import numpy as np
import gzip
import psutil
from . import study,deploy as d,supplement,replay
from ..trial.config import wire,write,read,require,digest
from ..scripts.rollup import csv_bytes


def ratio(first,second):return None if second==0 else first/second


def collect(base,entry,cohort,seed,shape):
    tag="%dx%d"%shape
    folder=base/tag
    stats=read(folder/"audit.json")
    seal=read(folder/"seal.json")
    identity=read(base/"seal.json")
    root=seal["settings"]["initial"]
    require(identity["seals"][tag]==digest(folder/"seal.json") and entry["seal"]==digest(base/"seal.json")
            and entry["cases"][tag]["audit"]==digest(folder/"audit.json") and
            entry["source"]==identity["archive"],"model seal")
    s=stats["s"]
    obs=stats["outcomes"]
    row=dict(cohort=cohort,seed=seed,shape=tag,full=d.N,true_failures=d.N-entry["strict"],
          scope=root["scope"],excluded=root["excluded"],eligible_nonpositive=obs["nonpositive_in_scope"],
          actual_failures_in_coverage=obs["actual_false_accept"],roots=root["roots"],dirty=root["dirty"],
          initial=root["initial"],s=s,true_misses=obs["true_misses"],full_support=root["scope"]-s,
          available=root["scope"]-s-root["initial"],prereq=int(0<s<=root["roots"]),
          setup_s=seal["setup_s"]+identity["prepare"],verify_setup_s=stats["binding_s"]+stats["relation_s"]+entry["prepare"])
    require(s==obs["obstacles"]==row["true_misses"]+row["eligible_nonpositive"] and
            not obs["actual_false_accept"],"scope census")
    for name in d.METHODS:
        policy=seal["results"][name]
        verified=stats["views"][name]
        raw=gzip.decompress((folder/(name+".gz")).read_bytes())
        require(sha256(raw).hexdigest()==policy["artifact"] and len(raw)==8*policy["cuts"] and
                policy["terminal"]==s and policy["rechecks"]==root["dirty"]+2*policy["cuts"],"bill")
        for k in ("cuts","rechecks","directional_visits","bytes","archive_s"):row[name+"_"+k]=policy[k]
        row[name+"_strategy_s"]=policy["seconds"]
        for k in ("read_s","verify_s"):row[name+"_"+k]=verified[k]
        row[name+"_work_s"]=sum(row[name+"_"+k] for k in ("strategy_s","read_s","verify_s","archive_s"))
        for b in d.BUDGETS:
            z=verified["values"][str(b)]
            require(z["used"]<=b and z["accepted"]<=row["full_support"],"invalid gain")
            row[f"{name}_{b}"]=z["accepted"]-row["initial"]
        for c in (1,2):row[f"{name}_diag{c}"]=verified["end"][str(c)]["accepted"]-row["initial"]
        row[f"{name}_auc"]=verified["area_until_2s"]
    return row


def rollup(rows):
    totals={k:sum(z[k] for z in rows) for k in rows[0]
            if k not in ("cohort","seed","shape") and not k.endswith("_s")}
    med={k:median(z[k] for z in rows) for k in rows[0] if k.endswith("_s")}
    diffs={}
    for alt in ("Symbol","Four","Middle","Signal"):
        baseline="Boolean"
        c1,c2=alt+"_cuts",baseline+"_cuts"
        eligible=[z[c1]/z[c2] for z in rows if z[c2]>0]
        wins=sum(z[c1]<z[c2] for z in rows)
        n=len(rows)
        obs=dict(n=n,nonzero=len(eligible),wins=wins,ties=sum(z[c1]==z[c2] for z in rows),
             failures=sum(z[c1]>z[c2] for z in rows),ratio=ratio(totals[c1],totals[c2]),
             ratio_median=median(eligible) if eligible else None)
        if eligible:
            rng=np.random.Generator(np.random.PCG64(202612223))
            x=np.asarray(eligible)
            medians=np.median(x[rng.integers(len(x),size=(10000,len(x)))],axis=1)
            obs["median_interval"]=np.quantile(medians,[.025,.975]).tolist()
        diffs[alt]=obs
    return dict(n=len(rows),totals=totals,medians=med,versus_boolean=diffs)


def primary(eight):
    detail=eight["versus_boolean"]["Symbol"]
    require(detail["n"]==32,"incomplete primary set")
    wins=detail["wins"]
    prob=sum(comb(32,i) for i in range(wins,33))/2**32
    return dict(wins=wins,sign_p=prob,passed=prob<=.05,full_nonzero=detail["nonzero"]==32,
                lower20=detail["nonzero"]==32 and detail["median_interval"][1]<.8)


def main(new,save):
    psutil.Process().cpu_affinity([16])
    records=[]
    if new:
        spec=supplement.verify()
        folder=supplement.OUT
        inventory=read(folder/"inventory.json")
        require([j for j,key in inventory]==[row["seed"] for row in spec["queue"]["ordered"]],"enrollment")
        for j,stamp in inventory:
            p=folder/str(j)
            require(digest(p/"closed.json")==stamp and
                    all(digest(p/f)==val for f,val in read(p/"closed.json")["files"].items()),"changed files")
            records.append(("additional",j,p/"deployment"))
    else:
        folder=study.OUT
        inventory=read(folder/"closed.json")
        require([(a,b) for a,b,key in inventory]==study.design()["queue"],"historical enrollment")
        for panel,seed,h in inventory:
            p=folder/panel/str(seed)
            require(digest(p/"complete.json")==h,"changed historical record")
            records.append((panel,seed,p))
    info=[]
    for cohort,seed,f in records:
        for shape in d.SHAPES:
            info.append(collect(f,read(f/"complete.json"),cohort,seed,shape))
    result={}
    for shape in ("8x8","3x5"):
        part=[r for r in info if r["shape"]==shape]
        result[shape]=rollup(part)
        if not new:
            for key in ("official","prospective"):
                result[shape+"_"+key]=rollup([x for x in part if x["cohort"]==key])
    if new:result["primary"]=primary(result["8x8"])
    for name,raw in (("models.csv",csv_bytes(info)),("summary.json",wire(result))):
        f=folder/name
        if save:write(f,raw)
        else:require(f.read_bytes()==raw,"summary changed")
    print(new,result.get("primary"),*[result[k]["versus_boolean"]["Symbol"] for k in ("8x8","3x5")])


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--save",action="store_true")
    a.add_argument("--new",action="store_true")
    opt=a.parse_args()
    main(opt.new,opt.save)
