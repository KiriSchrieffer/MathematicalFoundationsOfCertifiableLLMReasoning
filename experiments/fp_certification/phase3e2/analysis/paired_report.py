"""Verify and aggregate all paired_v1 artifacts without recomputing any classifier."""
from pathlib import Path
from statistics import median
from fractions import Fraction
from collections import Counter
from hashlib import sha256
import argparse
import gzip
import json
from ..scripts import paired as study,rollup
from ..trial.metrics import summarize
from ..pipeline import write,require,wire
from ..fast import packet as p
from ..scripts.restore import digest
from ..trial.config import background
from ..exhaustive.summary import load_failed
import numpy as np


def read(f):return json.loads(f.read_bytes())


def item(path,panel,seed,schedule):
    audit=read(path/"audit.json")
    require(audit["cohort"]==panel and audit["seed"]==seed and audit["seal"]==digest(path/"seal.json"),
            "identity changed")
    attempt=read(path/"attempt.json")
    meta=study.OUT/attempt["session"]/"build.json"
    require(attempt["build"]==digest(meta),"binary identity changed")
    builds=read(meta)
    fp=builds["proof"]["compile"]
    fs=builds["scan"]["seconds"]
    trial=audit["pair"]
    proof=trial["proof"]
    checked=proof["verified"]
    init=read(path/"seal.json")
    oracle=trial["scan"]
    ptime=trial["proof_timing"]["wall"]
    stime=trial["scan_timing"]["wall"]
    require(attempt["order"]==trial["order"]==schedule and trial["ids"]==init["negative_digest"] and
            proof["identity"]==init["identity"] and proof["header"]==init["header"],"changed run")
    covered=[]
    for filename in ("initial.gz","repeat0.gz"):
        body,identity=p.read_file(path/filename,proof["header"])
        require(identity==proof["identity"],"wrong stored proof")
        covered.append([(shape.shape,len(claims)) for shape,claims in body])
    require(covered[0]==covered[1],"status drift")
    raw=load_failed(panel,seed)
    require(len(raw)==audit["verified_ids"]==checked["refuted"]+checked["ties"] and
            sha256(raw).hexdigest()==trial["ids"] and checked["proved"]==oracle["strict"] and
            oracle["target_ties"]==checked["ties"],"external F0 disagreement")
    producer=proof["produced"]
    row=dict(panel=panel,seed=seed,first=schedule[0],inputs=checked["inputs"],proved=checked["proved"],
             strict_loss=checked["refuted"],ties=checked["ties"],proof_s=ptime,scan_s=stime,
             proof_cpu_s=trial["proof_timing"]["cpu"],scan_cpu_s=trial["scan_timing"]["cpu"],
             ratio=ptime/stime,cold_ratio=(ptime+fp)/(stime+fs),compile_proof_s=fp,compile_scan_s=fs,
             preseal_s=init["seconds"]["total"],integer_extra_s=init["integer_s"],
             bytes=proof["bytes"],uncompressed=proof["uncompressed"],
             process_high_mib=audit["batch_peak_bytes"]/2**20,
             memory_scope="cumulative process, not per method",proof_sha=proof["identity"],ids=trial["ids"])
    for key in ("band","reverse","terminal_groups"):row[key]=checked[key]
    for key in ("win","lose","tie"):
        for unit in ("inputs","groups","singletons"):
            field=key+"_"+unit
            row[field]=checked["terminal"].get(field,0)
    for key in ("all_rival_inputs","all_rival_classes","whole_pass","whole_reverse","slices",
                "active_total","reverse_groups","band_groups"):row[key]=producer[key]
    for key in ("box_calls","box_splits","box_single","directions"):row[key]=producer.get(key,0)
    for key,v in oracle["timing"].items():row["f0_"+key+"_s"]=v
    for key,v in proof["seconds"].items():row["pipeline_"+key+"_s"]=v
    for method,details in (("producer",producer),("verifier",checked)):
        for name,x in details["seconds"].items():row[method+"_"+name+"_s"]=x
    for j,table in enumerate(proof["model"]):
        for key in ("front","constants","projection"):row[f"construct{j}_{key}_s"]=table[key]
    return row


def main(save):
    background()
    cfg=study.design()
    require(read(study.OUT/"design.json")==cfg,"lock drift")
    rows=[item(study.OUT/tag/str(seed),tag,seed,order) for tag,seed,order in cfg["agenda"]]
    require(len(rows)==193,"incomplete batch")
    stats={}
    for cohort in ["official","prospective","all_four","five"]:
        pop=[r for r in rows if r["panel"]==cohort or (cohort=="all_four" and r["panel"]!="five")]
        indicators={k:summarize([x[k] for x in pop]) for k in pop[0]
                    if k.endswith(("_s","_ratio","_mib")) or k in ("ratio","bytes","uncompressed")}
        omit={"panel","seed","first","memory_scope","ids","proof_sha"}
        totals={k:sum(x[k] for x in pop) for k in pop[0] if k not in indicators and k not in omit}
        ratio_counts={key:{"faster":sum(x[key]<1 for x in pop),"saved20":sum(x[key]<.8 for x in pop)}
                      for key in ("ratio","cold_ratio")}
        seq={tag:summarize([x["ratio"] for x in pop if x["first"]==tag])
             for tag in ("proof","scan") if any(x["first"]==tag for x in pop)}
        item0=dict(n=len(pop),stats=indicators,counts=totals,ratio_counts=ratio_counts,order=seq,
            total_ratio=sum(x["proof_s"] for x in pop)/sum(x["scan_s"] for x in pop))
        stats[cohort]=item0
        print(cohort,len(pop),indicators["ratio"]["median"],indicators["cold_ratio"]["median"],ratio_counts)
    for name,data in (("summary.json",wire(stats)),("models.csv",rollup.csv_bytes(rows))):
        f=study.OUT/name
        if save:write(f,data)
        else:require(f.read_bytes()==data,"aggregate drift")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--save",action="store_true")
    main(parser.parse_args().save)
