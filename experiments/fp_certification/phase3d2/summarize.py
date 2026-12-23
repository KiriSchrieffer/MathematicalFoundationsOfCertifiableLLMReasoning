"""Reconstruct the paired analysis from verified ledgers, including first-credit counts."""
import argparse
import gzip
import json
from collections import Counter
from itertools import product
from pathlib import Path

from . import audit
from .experiment import ROOT, POLICIES, SEEDS, digest, wire, sha256
from ..phase3c.checker import require, load_official

RESULTS=ROOT/"results"
LIMITS=(4096,16384,32768)


def budget(rows,limit):
    """Common breadth-first schedule after depth zero. Admit siblings atomically."""
    b=set()
    h=set()
    spent=0
    seen_depth=0
    for row in rows:
        idx,d,axes,base,half,count,low,gate=row
        require(d>=seen_depth,"layer ordering")
        seen_depth=d
        if d:
            if spent==limit:
                break
            spent+=1
        if half:
            h.update(product(*axes))
        if base:
            b.update(product(*axes))
    require(spent%2==0 and b<=h,"unpaired split")
    return dict(windows=spent,base=len(b),combined=len(h))


def load(seed,policy,report):
    path=RESULTS/f"{policy}-{seed}.json.gz"
    meta=report["policies"][policy]
    payload=gzip.decompress(path.read_bytes())
    require(sha256(payload).hexdigest()==meta["raw_digest"],"wrong claim digest")
    doc=json.loads(payload)
    require(doc["model_sha256"]==report["model_sha256"] and doc["policy"]==policy
            and doc["seed"]==seed,"probe metadata")
    require(audit.audit(seed,[row[:6] for row in doc["records"]])==meta["audit"],"coverage replay")
    projected=dict(doc["proofs"])
    require(len(projected)==len(doc["proofs"]),"duplicate evidence")
    for index,(root,d,axes,b,h,n,lower,signal) in enumerate(doc["records"]):
        require((lower>=16)==bool(b) and lower<=signal,"gate or sign")
        if not b and signal>=-(1<<32):
            checks=projected.pop(index)
            require(checks and h==int(all(r["weighted"]>0 for r in checks)),"admission")
        else:
            require(b==h,"unjustified admission")
    require(not projected,"unreachable evidence")
    return doc


def totals():
    reports=[json.loads((RESULTS/f"pilot-{seed}.json").read_text("utf8")) for seed in SEEDS]
    for seed,r in zip(SEEDS,reports,strict=True):
        require(r["sources"]==digest() and r["seed"]==seed,"code or model changed")
        require(r["model_sha256"]==sha256(wire(load_official(seed))).hexdigest(),"model digest")
    result={}
    for policy in POLICIES:
        runs=[r["policies"][policy] for r in reports]
        checks=[a["audit"] for a in runs]
        prior=sum(a["old_certified"] for a in checks)
        domain=sum(a["domain"] for a in checks)
        strict=sum(a["f0_strict"] for a in checks)
        near_before=sum(sum(a["old_bins"][1:5]) for a in checks)
        near_possible=near_before+sum(sum(a["residual_bins"][1:5]) for a in checks)
        levels=[]
        spent=0
        for depth,parts in enumerate(zip(*(a["levels"] for a in checks),strict=True)):
            combined={k:sum(row[k] for row in parts) for k in parts[0] if k!="depth" and type(parts[0][k]) is int}
            spent+=combined["groups"]
            combined["total_groups"]=spent
            for variant in ("base","half"):
                bins=[sum(vals) for vals in zip(*(row[variant+"_bins"] for row in parts),strict=True)]
                combined[variant+"_bins"]=bins
                combined[variant+"_low"]=near_before+sum(bins[1:5])
                combined[variant+"_pct"]=100*combined[variant+"_total"]/domain
            combined["depth"]=depth
            combined["half_calls"]=sum(run["timings"][depth]["half_calls"] for run in runs)
            combined["rivals"]=sum(run["timings"][depth]["half_rivals"] for run in runs)
            levels.append(combined)
        equal={}
        for seed,report in zip(SEEDS,reports,strict=True):
            data=load(seed,policy,report)
            for lim in LIMITS:
                rec=budget(data["records"],lim)
                bucket=equal.setdefault(str(lim),Counter())
                bucket.update(rec)
        for key,row in equal.items():
            row.update(base_total=prior+row["base"],half_total=prior+row["combined"])
        result[policy]=dict(prior=prior,domain=domain,strict=strict,low_before=near_before,
                            low_population=near_possible,levels=levels,by_budget=equal)
    return dict(seeds=SEEDS,policies=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    dest=RESULTS/"summary.json"
    obj=totals()
    if parser.parse_args().write:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            json.dump(obj,f,indent=2)
    else:
        require(wire(obj)==wire(json.loads(dest.read_bytes())),"aggregate drift")
    for name,v in obj["policies"].items():
        print(name,[(a["base_total"],a["half_total"],a["gain_multi"]) for a in v["levels"]])
        print(v["by_budget"])
