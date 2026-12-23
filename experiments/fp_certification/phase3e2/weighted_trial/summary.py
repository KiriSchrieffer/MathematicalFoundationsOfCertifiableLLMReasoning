"""Predeclared finite-panel diagnostics. Full symbol and Boolean methods stay separate."""
from . import experiment as x
from statistics import median
from ..scripts.rollup import csv_bytes
import argparse
import psutil


def collect(pilot):
    entries=[dict(seed=123)] if pilot else x.check()["entries"]
    location=x.HIST if pilot else x.FRESH
    members=x.read(location/"receipts.json")
    records=[]
    seen=set()
    for ident,e in zip(members,entries,strict=True):
        p=location/str(e["seed"])
        closure=x.read(p/"closed.json")
        x.require(x.digest(p/"closed.json")==ident and
               all(x.digest(p/n)==v for n,v in closure["files"].items()),"incomplete")
        stats=x.read(p/"checked.json")
        reference=x.read(p/"truth.json")
        freeze=x.read(p/"sealed.json")
        x.require(stats["seal"]==x.digest(p/"sealed.json") and x.read(p/"attempt.json")["entry"]==e,"binding")
        if not pilot:x.require(x.read(p/"training.json")["signature"]==freeze["weights"],"weights")
        x.require(freeze["weights"] not in seen,"model repetition")
        seen.add(freeze["weights"])
        for row in stats["rows"]:
            oracle=reference["checks"][row["shape"]]
            x.require(oracle["actual_false_accept"]==0 and row["s"]==oracle["obstacles"],"false classification")
            records.append(dict(seed=e["seed"],weights=freeze["weights"],misses=oracle["true_misses"],
                in_scope_nonpositive=oracle["nonpositive_in_scope"],elapsed_s=closure["total_s"],
                peak=closure["peak"],scan_s=reference["full"]["elapsed_s"],**row))
    report={}
    for dims in x.tables.SHAPES:
        k=x.label(dims)
        per={}
        for method in x.solver.ORDER:
            current=[r for r in records if r["shape"]==k and r["name"]==method]
            isrow=method in ("Uniform","Weighted")
            control="Uniform" if isrow else "Largest"
            base=[r for r in records if r["shape"]==k and r["name"]==control]
            x.require(len(current)==len(entries) and all(u["seed"]==v["seed"] and u["s"]==v["s"] and
                      u["room"]==v["room"] for u,v in zip(current,base,strict=True)),"identity")
            keys=["steps","all_s","byte_count","directional_visits",*["at_"+str(b) for b in x.referee.POINTS]]
            keys+=(["weighted_area","weighted_s","weighted_first"] if isrow else ["area","at_s"])
            comparative={}
            for name in keys:
                minus=name in ("steps","all_s","byte_count","directional_visits")
                ratio=[a[name]/b[name] for a,b in zip(current,base,strict=True) if b[name]]
                deltas=[(a[name]-b[name])*(-1 if minus else 1) for a,b in zip(current,base,strict=True)]
                comparative[name]=dict(better=sum(d>0 for d in deltas),equal=sum(d==0 for d in deltas),
                         worse=sum(d<0 for d in deltas),n_ratio=len(ratio),median_ratio=median(ratio) if ratio else None)
            sums={z:sum(r[z] for r in current) for z,v in current[0].items()
                  if type(v) is int and z not in ("seed","peak")}
            times={z:median(r[z] for r in current) for z,v in current[0].items()
                  if type(v) is float or z in ("peak","byte_count")}
            per[method]=dict(versus=control,summary=sums,medians=times,comparisons=comparative)
        report[k]=per
    return report,records


def run(pilot,save):
    psutil.Process().cpu_affinity([14])
    meta,rows=collect(pilot)
    location=x.HIST if pilot else x.FRESH
    keys=sorted(set().union(*[set(r) for r in rows]))
    for n,data in (("summary.json",x.wire(meta)),("models.csv",csv_bytes([{k:r.get(k,"") for k in keys} for r in rows]))):
        dest=location/n
        if save:x.write(dest,data)
        else:x.require(dest.read_bytes()==data,"summary")
    for shape,c in meta.items():
        print(shape,c["Volume"]["comparisons"]["steps"],c["Weighted"]["comparisons"]["weighted_area"])


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--save",action="store_true")
    a.add_argument("--pilot",action="store_true")
    opt=a.parse_args()
    run(opt.pilot,opt.save)
