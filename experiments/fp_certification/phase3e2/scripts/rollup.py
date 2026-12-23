"""Post-seal paired estimates for the exhaustive historical audit. No solver imports this."""
import argparse
from collections import Counter
import csv
from io import StringIO
import json
import numpy as np

from ..pipeline import D,require,load_packet,signature,wire,write
from .restore import OLD,ROOT,digest
from .historical import OUT,configuration


def csv_rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def csv_bytes(rows):
    s=StringIO(newline="")
    writer=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode("utf-8")


def stats(v):
    a=np.array(v,dtype=np.float64)
    return {"sum":float(a.sum()),"mean":float(a.mean()),"median":float(np.median(a)),
            "min":float(a.min()),"p05":float(np.quantile(a,.05)),"p95":float(np.quantile(a,.95)),
            "max":float(a.max())}


def paired(numer,denom,seed=2026122207,n_boot=10000):
    a=np.array(numer,np.float64)
    b=np.array(denom,np.float64)
    require((b>0).all() and (a>0).all() and a.shape==b.shape,"paired endpoints")
    v=a/b
    rng=np.random.Generator(np.random.PCG64(seed))
    dist=np.median(v[rng.integers(len(v),size=(n_boot,len(v)))],axis=1)
    return dict(n=len(a),ratio_of_totals=float(a.sum()/b.sum()),
                median_ratio_CI95=np.quantile(dist,[.025,.975]).tolist(),
                median_saving_pct=float(100*(1-np.median(v))),
                better_20=int(np.sum(v<=.80)),better=int(np.sum(v<1.0)),
                **stats(v))


def check_artifact(path,m):
    rec=load_packet(path)
    require(signature(rec)==m["raw_sha256"] and rec["header"]==m["header"] and
            path.stat().st_size==m["bytes"] and len(wire(rec))==m["uncompressed"],"saved packet")


def gather():
    config=configuration()
    require(wire(config)==(OUT/"design.json").read_bytes(),"drift")
    old={(x["cohort"],int(x["seed"])):x for x in csv_rows(OLD/"report/models.csv")}
    diag={(x["cohort"],int(x["seed"]),int(x["input_id"])):x
          for x in csv_rows(ROOT/"diagnostics/results/misses.csv")}
    ledger=[]
    cases=[]
    for panel,seed,order in config["order"]:
        p=OUT/panel/str(seed)
        resource=json.loads((p/"resource.json").read_bytes())
        require(resource["status"]=="passed" and digest(p/"audit.json")==resource["digest"],"job failed")
        r=json.loads((p/"audit.json").read_bytes())
        m=r["methods"]
        c=r["check"]
        h=m["reference"]["header"]
        prior=old.pop((panel,seed))
        require(r["cohort"]==panel and r["seed"]==seed and list(m)==order,"method order")
        require(all(v["header"]==h for v in m.values()),"initial state mismatch")
        require(m["reference"]["raw_sha256"]==m["optimized"]["raw_sha256"],"signal changed")
        require(m["reference"]["verified"]==m["optimized"]["verified"],"replay changed")
        legacy=m["reference"]["verified"]["history"][-1]
        require([int(prior[x]) for x in ("signal_F4","signal_H","prior","strict","low","domain")]==
                [*legacy[-2:],h["accepted"],c["strict"],c["low"],D],"old ledger")
        require(c["acceptable"]==m["frontier"]["verified"]["claimed"] and
                c["upper"]==m["frontier"]["verified"]["ceiling"] and
                c["acceptable"]<=c["strict"]<=c["upper"] and
                c["false_accept"]==c["false_reject"]==0,"coverage error")
        require(c["strict"]-legacy[-1]==len(c["old_recovery"]),"missing cases")
        item=dict(cohort=panel,seed=seed,order="|".join(order),domain=D,calibration=int(seed in {123,17194,1951}),
                  prior=h["accepted"],signal_F4=legacy[-2],signal_H=legacy[-1],frontier=c["acceptable"],
                  strict=c["strict"],upper=c["upper"],low=c["low"],low_proved=c["certified_low"],
                  batch_peak_MiB=r["peak_bytes"]/2**20,n_cells=h["cells"],
                  missed=c["not_covered_correct"],unresolved=len(c["remaining_unknown"]),
                  recovered=0,recovered_multi=0,ledger=m["optimized"]["raw_sha256"],
                  classification=c["independent_id_digest"])
        for key in ("bulk","F4","H","N","negative","reverse","unknown"):
            item["area_"+key]=c["populations"][key]
            if key=="bulk":continue
            item["groups_"+key]=c["leaf_counts"].get(key,0)
            item["singles_"+key]=c["stats"].get(key+"_singles",0)
        for method in ("reference","optimized","frontier"):
            rec=m[method]
            check_artifact(p/(method+".json.gz"),rec)
            for k,v in rec["times"].items():item[method+"_"+k]=v
            item[method+"_bytes"]=rec["bytes"]
            item[method+"_raw"]=rec["uncompressed"]
            item[method+"_net"]=rec["times"]["total"]-rec["times"]["compile_included"]
        for x,(root_idx,kind,pop) in sorted(c["old_recovery"].items(),key=lambda p:int(p[0])):
            d=diag.pop((panel,seed,int(x)))
            require(root_idx==json.loads(d["ancestor_indices"])[0],"root mismatch")
            solved=int(kind in ("F4","H","N"))
            item["recovered"]+=solved
            item["recovered_multi"]+=solved*int(pop>1)
            cases.append(dict(cohort=panel,seed=seed,input_id=x,old_group=d["group_key"],cause=d["cause"],
                 old_size=int(d["terminal_size"]),old_point=d["point_first_success"],
                 rival=d["rival"],margin=d["margin"],real_sign=d["real_sign"],low=d["low"],
                 new_index=root_idx,new_proof=kind,new_size=pop,recovered=solved,
                 ledger_sha256=m["frontier"]["raw_sha256"]))
        item["lost_previous"]=c["not_covered_correct"]-(c["strict"]-legacy[-1]-item["recovered"])
        require(0<=item["lost_previous"]<=legacy[-1],"wrong overlap")
        ledger.append(item)
    require(not old and not diag and len(cases)==517,"not full panel")
    return ledger,cases


def summarize(ledger,cases):
    out={}
    for tag in ("all","official","prospective","without_three"):
        def match(r):
            return tag in ("all",r["cohort"]) or tag=="without_three" and r["seed"] not in {123,17194,1951}
        rows=[x for x in ledger if match(x)]
        failures=[x for x in cases if match(x)]
        def col(k):return [x[k] for x in rows]
        def score(k):return sum(col(k))
        fixed=("domain","prior","signal_F4","signal_H","frontier","strict","upper","low","low_proved",
               "n_cells","missed","unresolved","recovered","recovered_multi","lost_previous")
        pop={k:score(k) for k in rows[0] if k in fixed or k.startswith(("area_","groups_","singles_"))}
        times={k:stats(col(k)) for k in rows[0] if k.startswith(("reference_","optimized_","frontier_"))
               or k=="batch_peak_MiB"}
        ratios={k:paired(col("optimized_"+k),col("reference_"+k))
                for k in ("total","candidate","checking","net","setup","rebuild","search","verify")}
        pop["model_errors"]=pop["domain"]-pop["strict"]
        pop["net_pp"]=100*(pop["frontier"]-pop["signal_H"])/pop["domain"]
        pop["models_at_strict"]=sum(r["frontier"]==r["strict"] for r in rows)
        pop["models_exact_bracket"]=sum(r["frontier"]==r["upper"] for r in rows)
        pop["models_improved"]=sum(r["frontier"]>r["signal_H"] for r in rows)
        pop["models_lost_previous"]=sum(r["lost_previous"]>0 for r in rows)
        tab=Counter((x["cause"],x["new_proof"],"single" if x["new_size"]==1 else "multi") for x in failures)
        out[tag]=dict(n=len(rows),counts=pop,old_to_new={"|".join(k):v for k,v in sorted(tab.items())},
                      stats=times,optimized_over_reference=ratios)
    return out


def main(save):
    rows,cases=gather()
    report=summarize(rows,cases)
    data={"models.csv":csv_bytes(rows),"recovery.csv":csv_bytes(cases),"summary.json":wire(report)}
    for name,raw in data.items():
        path=OUT/name
        if save:write(path,raw)
        else:require(path.read_bytes()==raw,"changed "+name)
    for tag,v in report.items():
        print(tag,v["n"],v["counts"]["frontier"],v["counts"]["upper"],v["old_to_new"],
              v["optimized_over_reference"]["total"]["median_ratio_CI95"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    main(p.parse_args().save)
