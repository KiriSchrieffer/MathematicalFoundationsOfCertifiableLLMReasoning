"""Read-only threshold curves. Nominal failures are not counted as newly sensitive."""
from collections import Counter
from pathlib import Path
from statistics import median
from hashlib import sha256
from itertools import product
from . import study as s
from .study import digest,read,verify,wire,require,csv_bytes,write,HERE,RADII
import psutil
import argparse


def one(p,entry):
    receipt=read(p/"closed.json")
    require(receipt["entry"]==entry and all(digest(p/f)==v for f,v in receipt["files"].items()),"model ledger")
    model=read(p/"sealed.json")
    truth=read(p/"full.json")
    checked=read(p/"evidence.json")
    require(checked["seal"]==digest(p/"sealed.json") and checked["archive"]==model["archive"],"archive")
    d=32
    row=dict(cohort=entry.get("panel","extra"),shape=entry["shape"],seed=entry["seed"],
            weights=model["weights"],peak=receipt["peak"],job_s=receipt["elapsed"])
    detail=[]
    for h in RADII:
        v=checked["radii"][str(h)]["data"]
        a=model["initial"][str(h)]
        counts=Counter(v["counts"])
        require(all((k in counts) == (counts["band"]>0) for k in ("terminal_groups","terminal_singletons")),
                "only empty bands can omit both zero terminal counts")
        hist=v["hist"]
        domain=64**int(entry["shape"].split("-")[0])
        require(len(hist)==d+2 and sum(hist)==domain and hist[0]==truth["errors"] and
                truth["signature"]==v["id_sha256"],"zero-budget mismatch")
        row.update(domain=domain,nominal_errors=hist[0],strict=domain-hist[0])
        tag=f"h{h}_"
        for i in range(d+1):
            row[tag+"budget"+str(i)]=sum(hist[i+1:])
        row[tag+"one"]=hist[1]
        row[tag+"all"]=sum(hist[1:-1])
        row[tag+"screened"]=counts["safe_all"]
        row[tag+"band"]=counts["band"]
        row[tag+"recovered"]=hist[-1]-counts["safe_all"]
        row[tag+"box_count"]=counts["terminal_groups"]
        row[tag+"singleton_boxes"]=counts["terminal_singletons"]
        row[tag+"programs"]=a["info"]["statistics"].get("programs",0)
        row[tag+"max_width"]=a["info"]["statistics"].get("width",0)
        row[tag+"states"]=a["info"]["statistics"].get("prefix_states",0)
        row[tag+"generate_s"]=a["generating"]
        row[tag+"write_s"]=a["committing"]
        row[tag+"load_s"]=checked["radii"][str(h)]["load_s"]
        row[tag+"verify_s"]=v["total_s"]
        row[tag+"bytes"]=a["bytes"]
        row[tag+"critical_checked"]=counts.get("witness_checks",0)
        require(row[tag+"all"]==row[tag+"critical_checked"],"counterexample check")
        for claim in v["witnesses"]:
            for x in product(*claim["axes"]):
                detail.append(dict(cohort=row["cohort"],shape=row["shape"],seed=row["seed"],radius=h,
                  x=" ".join(map(str,x)),price=claim["fee"],rival=claim["rival"],mask=claim["mask"],
                  weight_digest=model["weights"]))
    require(not row["h0_all"] and row["h8_all"]>=row["h1_all"],"nonmonotone")
    return row,detail


def run(scope,save):
    psutil.Process().cpu_affinity([14])
    spec=verify()
    folder=HERE/scope
    entries=spec["extra"]["seeds"] if scope=="extra" else spec["history"]
    statuses=read(folder/"list.json")
    data=[]
    witnesses=[]
    for e,h in zip(entries,statuses,strict=True):
        path=folder/e.get("panel",e["shape"])/str(e["seed"])
        require(digest(path/"closed.json")==h,"cost ledger")
        a,b=one(path,e)
        data.append(a)
        witnesses.extend(b)
    require(len({row["weights"] for row in data})==len(entries),"duplicate model")
    report={}
    for shape in ("4-64","5-64"):
        group=[r for r in data if r["shape"]==shape]
        def values(k):return [a[k] for a in group]
        summary=dict(n=len(group),domain=sum(values("domain")),strict=sum(values("strict")),
             original_failures=sum(values("nominal_errors")),time=median(values("job_s")),
             peak=max(values("peak")))
        for h in RADII:
            prefix=f"h{h}_"
            chosen={k[len(prefix):]:sum(values(k)) for k in group[0] if k.startswith(prefix) and
                    not k.endswith(("_s","_bytes","max_width"))}
            costs={k[len(prefix):]:median(values(k)) for k in group[0] if k.startswith(prefix) and
                    k.endswith(("_s","_bytes"))}
            summary[str(h)]=dict(counts=chosen,medians=costs,max_width=max(values(prefix+"max_width")),
                                 cases=sum(x>0 for x in values(prefix+"all")),
                                 one_row=sum(x>0 for x in values(prefix+"one")))
            print(scope,shape,h,chosen["one"],chosen["all"],summary[str(h)]["cases"],chosen["recovered"])
        report[shape]=summary
    for name,raw in [("models.csv",csv_bytes(data)),("summary.json",wire(report)),
                ("changes.csv",csv_bytes(witnesses) if witnesses else b"no_sensitive_inputs\n")]:
        f=folder/name
        if save:write(f,raw)
        else:require(f.read_bytes()==raw,"summary drift")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--scope",choices=("history","extra"),required=True)
    p.add_argument("--save",action="store_true")
    opt=p.parse_args()
    run(opt.scope,opt.save)
