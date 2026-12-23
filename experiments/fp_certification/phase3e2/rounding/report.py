"""Predeclared accounting for the last arithmetic comparison, always by intact rectangle."""
from collections import Counter
from statistics import median
from pathlib import Path
from hashlib import sha256
from math import prod
from . import study
from ..scripts.rollup import csv_bytes
from ..trial.config import read,gzread,wire,write,require,digest
import argparse
import psutil


def item(path,shape,seed,cohort):
    sealed=read(path/"seal.json")
    checked=read(path/"audit.json")
    rec=sealed["measurement"]
    require(digest(path/"groups.json.gz")==rec["receipt"],"damaged archive")
    data=gzread(path/"groups.json.gz")
    require(sha256(wire(study.verify.strip(data))).hexdigest()==rec["semantic"],"different expressions")
    require(data["source"]==sealed["weights"],
            "binding")
    answer=dict(cohort=cohort,shape=shape,seed=seed,weights=data["source"],
          eligible=sealed["stats"].get("band",0),singles=sealed["stats"].get("singletons",0),
          multiple=sealed["stats"].get("multiple",0),blocks=sealed["stats"].get("blocks",0),
          generation_s=rec["generation"],write_read_s=rec["write_read"],replay_s=rec["replay"],
          bytes=rec["bytes"],audit_s=checked["audit_s"])
    c=Counter(checked["counts"])
    c.update(checked["thresholds"])
    require(c["moving_inputs"]+c["fixed_inputs"]==answer["multiple"] and answer["eligible"]==
            answer["singles"]+answer["multiple"] and answer["blocks"]==len(data["groups"]) and
            c["fixed_prior_passed"]+c["aggregate31_extra_groups"]==c["fixed_aggregate31_passed"]<=
            c["fixed_all_strict"],"eligibility")
    for name in ("fixed_inputs","fixed_groups","fixed_all_strict","fixed_pure_mass","fixed_positive",
        "moving_groups","moving_inputs","moving_all_strict","fixed_genuinely_multi",
        "fixed_directions","fixed_R_improvement","fixed_exact_product_improvement",
        "checked_directions","strict_prior_failure","potential_quantum_case","phase_independent",
        "bins_independent","one_free","axis_options","ties"):
        answer[name]=c[name]
    for name in ("H","mixed","N","prior","prefix","endpoint","R","boost","aligned","aligned_extra",
                 "aggregate0","aggregate16","aggregate31","without_bins","without_phase",
                 "Z_global0_phase","Z_span0_phase","Z_span16_phase","Z_prefix31_phase","Z_prefix31_rounded",
                 "Z_span31_phase","W_span16_phase","W_prefix31_phase","W_prefix31_signed","W_span31_phase"):
        answer[name+"_groups"]=c["fixed_"+name+"_passed"]
        answer[name+"_members"]=c["fixed_"+name+"_credited"]
    for threshold in (0,16,31):
        for key in ("groups","inputs","two_axes"):
            label=f"aggregate{threshold}_extra_{key}"
            answer[label]=c[label]
    results=[]
    for example in checked["examples"]:
        record=data["groups"][example["number"]]
        require(record["mass"]==example["size"] and record["axes"]==example["axes"] and
                record["fixed"],"positive example reference")
        new=record["votes"]["aggregate31"] and not record["votes"]["prior"]
        results.append(dict(seed=seed,shape=shape,cohort=cohort,eligible=example["number"],
                    activated=new,axes=str(record["axes"]),free=example["free"],size=example["size"],
                    minimum=example["minimum"],baseline=record["votes"]["prior"],
                    at0=record["votes"]["aggregate0"],at16=record["votes"]["aggregate16"],
                    at31=record["votes"]["aggregate31"],half=record["votes"]["without_bins"],
                    no_lattice=record["votes"]["without_phase"]))
    if cohort=="new":
        truth=read(path/"truth.json")
        proof=read(path/"sparse.json")
        require(truth["strict"]==proof["verified"]["proved"] and truth["target_ties"]==proof["verified"]["ties"],
                "truth proof")
        answer.update(domain=truth["domain"],strict=truth["strict"],target_ties=truth["target_ties"],
                      strict_loss=truth["strict_wrong"],scan_s=truth["elapsed_s"],fast_s=proof["seconds"]["total"])
    return answer,results,c,checked["times"]


def collect(new):
    rows=[]
    receipts=[]
    if new:
        doc=study.check()
        for row in doc["allocation"]["ordered"]:
            key=row["seed"]
            path=study.NEW/str(key)
            meta=read(path/"closed.json")
            require(read(path/"start.json")["entry"]==row and
                    all(digest(path/f)==value for f,value in meta["files"].items()),"unsealed case")
            rows.append((path,"5-64",key,"new"))
            receipts.append([key,digest(path/"closed.json")])
    else:
        plan=read(study.OLD/"plan.json")
        require(all(digest(study.HERE/file)==key for file,key in plan["programs"].items()),"changed exploration")
        for tag,seed in plan["rows"]:
            path=study.OLD/tag/str(seed)
            rows.append((path,"5-64" if tag=="five" else "4-64",seed,tag))
            receipts.append([tag,seed,digest(path/"audit.json"),digest(path/"seal.json")])
    details=[]
    examples=[]
    full={}
    for path,shape,seed,tag in rows:
        row,eligible,counts,times=item(path,shape,seed,tag)
        details.append(row)
        examples.extend(eligible)
        group=full.setdefault(tag,dict(n=0,counts=Counter(),seconds=Counter(),totals=Counter()))
        group["n"]+=1
        group["counts"].update(counts)
        group["seconds"].update(times)
        group["totals"].update({k:v for k,v in row.items() if type(v) is int and k!="seed"})
    for tag,r in full.items():
        choices=[z for z in details if z["cohort"]==tag]
        require(len({x["weights"] for x in choices})==len(choices),"repeated model")
        r["winners"]={k:sum(x[k]>0 for x in choices) for k in
           ("blocks","fixed_all_strict","fixed_pure_mass","aggregate0_extra_groups","aggregate16_extra_groups",
            "aggregate31_extra_groups","aggregate31_extra_two_axes","phase_independent","bins_independent")}
        r["median"]={k:median(x[k] for x in choices) for k in choices[0] if k.endswith("_s") or k=="bytes"}
    return dict(models=len(details),receipts=receipts,by_source=full),details,examples


def main(new,save):
    psutil.Process().cpu_affinity([18])
    dest=study.NEW if new else study.OLD
    stats,rows,examples=collect(new)
    for name,data in (("summary.json",wire(stats)),("models.csv",csv_bytes(rows)),
                      ("pure.csv",csv_bytes(examples) if examples else b"no_all_strict_group\n")):
        if save:write(dest/name,data)
        else:require((dest/name).read_bytes()==data,"changed summary")
    for key,record in stats["by_source"].items():
        x=record["totals"]
        print(key,record["n"],x["fixed_groups"],x["fixed_all_strict"],x["prior_groups"],
              x["aggregate16_groups"],x["aggregate31_groups"],x["phase_independent"],record["winners"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--new",action="store_true")
    p.add_argument("--save",action="store_true")
    a=p.parse_args()
    main(a.new,a.save)
