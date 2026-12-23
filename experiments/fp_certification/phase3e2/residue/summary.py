"""Locked counters. The full profile includes failed groups and dominated requests."""
import argparse
from statistics import median
from collections import Counter
import psutil
from . import study as s
from ..trial.config import wire,digest,write,read,require
from ..scripts.rollup import csv_bytes


def summarize(mode):
    dev=mode=="development"
    folder=s.DEV if dev else s.FINAL
    roster=s.cases(dev)
    checks=read(folder/"receipts.json")
    models=[]
    cells=[]
    costs=[Counter() for i in range(32)]
    for e,sha in zip(roster,checks,strict=True):
        f=folder/str(e["seed"])
        require(digest(f/"closed.json")==sha,"closure")
        meta=read(f/"closed.json")
        require(all(digest(f/p)==d for p,d in meta["digests"].items()),"drift")
        seal=read(f/"sealed.json")
        require(read(f/"attempt.json")["entry"]==e and digest(f/"proof.gz")==seal["outputs"],"identity")
        pre=read(f/"checked.json")
        post=read(f/"post.json")
        old=read(s.numeric.NEW/f.name/"audit.json" if dev else f/"reference.json")
        ints=Counter()
        groups=post["rows"]
        require(len(groups)==old["counts"].get("fixed_groups",0) and
               sum(g["all_strict"] for g in groups)==old["counts"].get("fixed_all_strict",0) and
               sum(g["before"] for g in groups)==old["counts"].get("fixed_aggregate31_passed",0),
               "eligibility")
        for baseline,g in zip(pre["results"],groups,strict=True):
            require(wire(baseline)==wire({k:g[k] for k in baseline}),"votes changed")
            require(g["positive"]+g["ties"]+g["negative"]==g["mass"] and
                    (g["all_strict"] or not (g["memoryless"] or g["linked"] or g["before"])),"bad vote")
            cells.append(dict(seed=e["seed"],weights=seal["weights"],**g))
            for field in ("directions","partial_symbols","partial_states","suffixes","tighter","new_steps"):
                ints[field]+=g[field]
            for label,passes in [("all",True)]+[(key,g[key]) for key in
                ("H","N","prior","before","span31","all_strict","blocked","zero","narrow","mid",
                 "memoryless","linked","linked_only","newly","newly_mid")]+[
                     ("union",g["linked"] or g["before"]),("after_span",g["newly"] and not g["span31"]),
                     ("reduced",g["linked"] and g["minimum_linked"]<g["minimum_old"]),
                     ("common",g["memoryless"] and g["linked"]),
                     ("saves",g["memoryless"] and g["pay_linked"]<g["pay_old"])]:
                for tag,yes in (("",True),("two_",g["free"]>=2)):
                    ints[tag+label+"_groups"]+=int(passes and yes)
                    ints[tag+label+"_inputs"]+=g["mass"]*int(passes and yes)
            if g["memoryless"]:
                ints["columns_base"]+=g["pay_old"]
                ints["columns_tight"]+=g["pay_linked"]
                if g["free"]>=2:
                    ints["columns_base_two"]+=g["pay_old"]
                    ints["columns_tight_two"]+=g["pay_linked"]
            for r,cell in enumerate(costs):
                for t in ("old","linked"):
                    good=g["minimum_"+t]<=r
                    cell[t+"_groups"]+=int(good)
                    cell[t+"_inputs"]+=g["mass"]*int(good)
                    cell[t+"_new"]+=int(good and not g["before"])
                    cell[t+"_new_two"]+=int(good and not g["before"] and g["free"]>=2)
                    cell[t+"_two"]+=int(good and g["free"]>=2)
                cell["independent"]+=int(g["minimum_linked"]<=r<g["minimum_old"])
                cell["independent_two"]+=int(g["minimum_linked"]<=r<g["minimum_old"] and g["free"]>=2)
        for k in ("columns_base","columns_tight","columns_base_two","columns_tight_two"):ints[k]+=0
        require(ints["partial_states"]*32==post["counts"].get("audited",0) and
                ints["columns_base"]>=ints["columns_tight"],"checks")
        truth=read(s.numeric.NEW/f.name/"truth.json" if dev else f/"truth.json")
        sparse=read(s.numeric.NEW/f.name/"sparse.json" if dev else f/"sparse.json")
        require(truth["strict"]==sparse["verified"]["proved"] and
                truth["target_ties"]==sparse["verified"]["ties"],"concrete labels")
        models.append(dict(seed=e["seed"],weights=seal["weights"],domain=truth["domain"],strict=truth["strict"],
            loss=truth["strict_wrong"],ties=truth["target_ties"],eligible=post["counts"].get("members",0),
            moving=old["counts"].get("moving_groups",0),scan_s=truth["elapsed_s"],time_s=meta["elapsed"],
            baseline_s=seal["baseline"]["generation"],baseline_verify_s=seal["baseline"]["replay"],
            prepare_s=pre["population_s"],generation_s=seal["generation"],verify_s=pre["independent_s"],
            write_read_s=seal["write_read"],bytes=seal["bytes"],peak=meta["peak"],audit_s=post["audit_s"],**ints))
    require(len({m["weights"] for m in models})==len(roster),"distinct weights")
    numeric=sorted({k for m in models for k,v in m.items() if type(v) is int and k not in
                   ("seed","bytes","peak")})
    times=[k for k in models[0] if k.endswith("_s") or k in ("bytes","peak")]
    for m in models:
        for k in numeric:m.setdefault(k,0)
    models=[{k:m[k] for k in sorted(m)} for m in models]
    total={k:sum(m[k] for m in models) for k in numeric}
    summary=dict(n=len(roster),counts=total,winners={k:sum(m[k]>0 for m in models) for k in numeric},
              medians={k:median(m[k] for m in models) for k in times},
              peak=max(m["peak"] for m in models),receipts=digest(folder/"receipts.json"))
    return folder,summary,models,cells,[dict(columns=r,**v) for r,v in enumerate(costs)]


def run(mode,save):
    psutil.Process().cpu_affinity([16])
    dest,report,models,groups,curve=summarize(mode)
    for name,doc in (("summary.json",wire(report)),("models.csv",csv_bytes(models)),
        ("groups.csv",csv_bytes(groups) if groups else b"no_blocks\n"),("budget.csv",csv_bytes(curve))):
        if save:write(dest/name,doc)
        else:require((dest/name).read_bytes()==doc,"record changed")
    print(mode,report["n"],{k:report["counts"].get(k,0) for k in
           ("all_groups","all_strict_groups","before_groups","newly_groups","two_newly_groups",
            "linked_only_groups","columns_base","columns_tight","two_reduced_groups")})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--scope",choices=("development","test"),required=True)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    run(args.scope,args.save)
