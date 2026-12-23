"""Retrospective evidence only. The inference module does not import this file."""
import csv
from collections import defaultdict
from itertools import product
from io import StringIO
import json
from pathlib import Path
from time import perf_counter
from ..diagnostics.frozen import (Frozen, archive_index, load, identifier, path_index, sha, wire)
from ...phase3c.checker import require

HERE=Path(__file__).resolve().parent
RESULTS=HERE/"results"


def rows():
    raw=load("report/models.csv",archive_index())
    data=list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
    require(len(data)==len({x["weight_sha256"] for x in data})==183,"historical cohort")
    require(all(t["status"]=="complete" for t in data),"historical missingness")
    return data


def last_greater(n):
    return (n&63)>max(n>>18,(n>>12)&63,(n>>6)&63)


def audit(row):
    old=Frozen(row["cohort"],int(row["seed"]))
    require(old.weight==row["weight_sha256"],"model key mismatch")
    groups=old.roots
    buckets=["inside" if r[4]==-1 else "strict_last" if r[0][2]==3 else "other"
             for r in groups]
    metrics=defaultdict(int)
    metrics["roots_inside"]=buckets.count("inside")
    metrics["inside_size"]=sum(r[3] for r,b in zip(groups,buckets,strict=True) if b=="inside")
    metrics["strict_last_roots"]=buckets.count("strict_last")
    controls={}
    root_assignment={}
    for policy in ("signal","middle"):
        records=old.sets[policy]["records"]
        parents=old.parents if policy=="signal" else path_index(records)
        expanded=set(parents.values())
        seen=set()
        h_set=set()
        f_set=set()
        for i,(index,d,axes,f,h,n,level,gate) in enumerate(records):
            if d==0:
                if buckets[index]=="other":
                    require(n<=4 and sum(len(a)>1 for a in axes)<=1,"outside dimensional reduction")
                if buckets[index]=="strict_last":
                    require(groups[index][0][0]==groups[index][0][1],"non-max final token")
                    metrics["both_axes"]+=int(sum(len(a)>1 for a in axes)==2 and policy=="signal")
                    metrics["strict_last_mass"]+=n*int(policy=="signal")
                if policy=="signal":
                    for x in product(*axes):
                        number=identifier(x)
                        require(number not in root_assignment,"overlapping roots")
                        root_assignment[number]=buckets[index]
            if policy=="signal" and h and not f:
                metrics["H_group_evidence"]+=1
            if d and records[parents[i]][4]:
                require(h,"H evidence not inherited")
            if i in expanded:
                continue
            ids={identifier(x) for x in product(*axes)}
            require(len(ids)==n and not seen.intersection(ids),"leaf partition")
            seen.update(ids)
            if f:f_set.update(ids)
            if h:h_set.update(ids)
            if buckets[index]=="other":
                require(f or n==1,"nonclosed one-dimensional leaf")
            if not h:
                wrong=len(ids & old.fail)
                tag="pure_false" if wrong==n else "pure_true" if wrong==0 else "mixed"
                metrics[policy+"_"+tag+"_cells"]+=1
                metrics[policy+"_"+tag+"_positives"]+=n-wrong
        require(seen==root_assignment.keys() and len(seen)==int(row["residual"]),"initial domain")
        for suffix,x in (("F4",f_set),("H",h_set)):
            key=policy+"_"+suffix
            require(len(x)+int(row["prior"])==int(row[key]) and not x.intersection(old.fail),key)
            controls[key]=x
    s,m=controls["signal_H"],controls["middle_H"]
    for key,subset in (("split_gain",s-m),("split_loss",m-s),
                       ("diff_H",s-controls["signal_F4"]),
                       ("remaining",root_assignment.keys()-s-old.fail),
                       ("diff_F4_positive",controls["signal_F4"]-controls["middle_F4"]),
                       ("diff_F4_negative",controls["middle_F4"]-controls["signal_F4"])):
        if key in row:
            require(len(subset)==int(row[key]),key+" aggregate mismatch")
        for reason in ("strict_last","other","inside"):
            metrics[key+"_"+reason]=sum(root_assignment[i]==reason for i in subset)
        metrics[key+"_last"]=sum(map(last_greater,subset))
        if key.startswith(("split","diff_F4")):
            require(not metrics[key+"_other"],"one-axis discrepancy")
    return dict(cohort=old.cohort,seed=old.seed,weights=old.weight,**metrics)


def save_csv(path,items):
    stream=StringIO(newline="")
    fields=list(dict.fromkeys(k for row in items for k in row))
    writer=csv.DictWriter(stream,fieldnames=fields,restval=0)
    writer.writeheader()
    writer.writerows(items)
    data=stream.getvalue().encode("utf-8")
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        require(path.read_bytes()==data,"archive comparison "+str(path))
    else:
        with path.open("xb") as h:h.write(data)
    return sha(data)


if __name__=="__main__":
    start=perf_counter()
    out=[]
    for i,r in enumerate(rows()):
        out.append(audit(r))
        if i%10==0:print(i,round(perf_counter()-start,2),flush=True)
    print(save_csv(RESULTS/"strata.csv",out))
