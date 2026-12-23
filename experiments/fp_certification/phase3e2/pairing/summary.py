"""Frozen dense-access evaluation, per-shape and per-model equal weight."""
from . import study as m
from ..scripts.rollup import csv_bytes
import argparse
from statistics import median
import psutil


def collect(pilot):
    base=m.HERE/"old" if pilot else m.OUT
    entries=[dict(seed=123)] if pilot else m.verify()["queue"]
    closures=[] if pilot else m.read(base/"receipts.json")
    ledgers=[]
    ids=[]
    for i,entry in enumerate(entries):
        p=base/str(entry["seed"])
        seal=m.read(p/"sealed.json")
        final=m.read(p/"closed.json")
        ids.append(seal["weight"])
        if not pilot:
            m.require(closures[i]==m.digest(p/"closed.json") and m.read(p/"attempt.json")["entry"]==entry
               and m.read(p/"training.json")["signature"]==seal["weight"],"model binding")
        m.require(all(m.digest(p/k)==d for k,d in final["files"].items()),"bad ledger")
        packet=m.read(p/"replayed.json")
        m.require(packet["sealed"]==m.digest(p/"sealed.json"),"order")
        truth=m.read(p/"truth.json")
        m.require(len(packet["rows"])==len(m.policy.METHODS)*len(m.deploy.SHAPES),"missing stratum")
        for row in packet["rows"]:
            snap=truth["checks"][row["shape"]]
            m.require(not snap["actual_false_accept"] and snap["obstacles"]==row["s"] and
                      row["s"]==snap["true_misses"]+snap["nonpositive_in_scope"],"coverage")
            ledgers.append(dict(seed=entry["seed"],weights=seal["weight"],peak=final["peak"],
                 n_truth=truth["full"]["domain"],strict_truth=truth["full"]["strict"],
                 ties_truth=truth["full"]["target_ties"],scan_s=truth["full"]["elapsed_s"],
                 misses=snap["true_misses"],actual_fails=snap["nonpositive_in_scope"],**row))
    m.require(len(set(ids))==len(entries),"weight duplication")
    report={}
    for a in m.deploy.SHAPES:
        name=m.key(a)
        buckets={k:[row for row in ledgers if row["shape"]==name and row["method"]==k] for k in m.policy.METHODS}
        ctrl=buckets["Largest"]
        stat={}
        for label,rows in buckets.items():
            m.require(len(rows)==len(ctrl)==len(entries) and all(
                  r["seed"]==s["seed"] and r["s"]==s["s"] and r["room"]==s["room"]
                  for r,s in zip(rows,ctrl,strict=True)),"wrong population")
            metrics={}
            for k in ("steps","area","s_gain","first","twice_gain","full_s","visits","bytes",
                     *("b"+str(b) for b in m.BUDGETS)):
                cost=k in ("steps","visits","bytes","full_s")
                converted=[(c[k]-v[k] if cost else v[k]-c[k]) for v,c in zip(rows,ctrl,strict=True)]
                ratios=[v[k]/c[k] for v,c in zip(rows,ctrl,strict=True) if c[k]>0]
                metrics[k]=dict(better=sum(t>0 for t in converted),worse=sum(t<0 for t in converted),
                         equal=sum(t==0 for t in converted),valid_ratio=len(ratios),
                         ratio=median(ratios) if ratios else None)
            total={k:sum(r[k] for r in rows) for k in rows[0] if type(rows[0][k]) is int and k not in ("seed","peak")}
            pricing={k:median(r[k] for r in rows) for k in rows[0] if k.endswith("_s") or k in ("peak","bytes")}
            stat[label]=dict(totals=total,median=pricing,versus_largest=metrics)
        report[name]=stat
    return base,report,ledgers


def main(save,pilot):
    psutil.Process().cpu_affinity([14])
    base,stats,rows=collect(pilot)
    for name,blob in (("summary.json",m.wire(stats)),("models.csv",csv_bytes(rows))):
        if save:m.write(base/name,blob)
        else:m.require((base/name).read_bytes()==blob,"new summary")
    for n,v in stats.items():
        print(n,{key:[a["totals"]["steps"],a["versus_largest"]["steps"]["better"]] for key,a in v.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    main(a.save,a.pilot)
