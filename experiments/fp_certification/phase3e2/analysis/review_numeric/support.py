"""Set-level cross-checks across fixed-trigger variants and the disjoint frontier."""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import argparse
from .common import HERE,Record,need,output,sha,mem,cid


def ids(table):
    return [dict(seed=s,x=list(x),input_id=cid(x)) for s,x in sorted(table)]


def route(row,x):
    return all(t in a for t,a in zip(x,row[2],strict=True))


def origin(k):
    seed,x=k
    r=Record(seed)
    rows=r.old("optimized.gz")["ledger"]["records"]
    last=[(i,line) for i,line in enumerate(rows) if route(line,x)]
    fail=r.failures()
    need(last and all(not a[4] for i,a in last),"expected a missed item")
    j,rec=last[-1]
    bad=[v for v in product(*rec[2]) if cid(v) in fail]
    need(x not in bad and bad,"mixed terminal")
    return dict(seed=seed,x=x,indices=[i for i,r in last],terminal=j,size=rec[5],gate44=rec[7],failed=bad)


def run():
    inputs=[HERE/(n+".json") for n in ("panel","controlled","precheck","endpoints")]
    panel,local,near,cases=[json.loads(f.read_bytes()) for f in inputs]
    for doc in (panel,local,near,cases):
        for f,digest in (doc.get("sources") or doc.get("reviewed")).items():
            p=HERE/f
            if p.is_file():
                need(sha(p.read_bytes())==digest,"changed internal proof inputs")
    calls=[z for m in panel["models"] for z in m["cases"]]
    names=sorted(calls[0]["scores"])
    groups={k:set() for k in names}
    direct_multi={k:set() for k in names}
    net={k:set() for k in names}
    only_multi={k:set() for k in names}
    exposures=set()
    for t in calls:
        seed=t["seed"]
        need(set(t["scores"])==set(names),"changed comparison")
        for x in t["inputs"]:
            exposures.add((seed,tuple(x["x"])))
        for method,z in t["scores"].items():
            if z>0:
                g=seed,t["index"]
                groups[method].add(g)
                if t["size"]>1:
                    direct_multi[method].add(g)
                for x in t["inputs"]:
                    if not x["F4"]:
                        key=seed,tuple(x["x"])
                        net[method].add(key)
                        if t["size"]>1:
                            only_multi[method].add(key)
    summaries={}
    for k in names:
        checked=panel["summary"]["methods"][k]
        need((len(groups[k]),len(direct_multi[k]),len(net[k]))==
            tuple(checked.get(name,0) for name in ("cells","cells_multi","net")),"aggregate mismatch")
        summaries[k]=dict(direct=len(groups[k]),multi=len(direct_multi[k]),
            multi_proved_alone=len(only_multi[k]),net=len(net[k]),net_models=len({s for s,x in net[k]}),
            more_H=len(net[k]-net["H"]),missing_H=len(net["H"]-net[k]))
    def delta(x,y):
        return dict(groups_more=sorted(groups[x]-groups[y]),groups_less=sorted(groups[y]-groups[x]),
                    direct_multi_more=sorted(direct_multi[x]-direct_multi[y]),
                    direct_multi_less=sorted(direct_multi[y]-direct_multi[x]),
                    more=ids(net[x]-net[y]),less=ids(net[y]-net[x]),
                    extra_multi_alone=ids(only_multi[x]-only_multi[y]),
                    missing_multi_alone=ids(only_multi[y]-only_multi[x]))
    checks={}
    for p,q in (("N","H"),("H","H_mixed"),("N","N_relative"),("N","P"),("N","S"),
                ("N","N_zero"),("N","N_three"),("F_31","F"),("F","F_8"),
                ("S","S_old_output"),("H_opt","H_separate"),("H_opt","H_absolute"),
                ("F","F_add_symmetric"),("F","F_no_condition")):
        checks[p+"_over_"+q]=delta(p,q)
    new={k:set() for k in ("H","N")}
    all_multi=[]
    for model in local["models"]:
        for c in model["frontier"]:
            for k in ("H","N"):
                if c[k+"_standalone"]:
                    new[k].update((model["seed"],x) for x in product(*c["axes"]))
            if c["size"]>1:
                all_multi.append(dict(c,seed=model["seed"]))
    fronts=dict(positive_multi=all_multi,N_only=ids(new["N"]-new["H"]),H_only=ids(new["H"]-new["N"]),
                diff_N_from_old=ids(new["N"]-net["N"]),diff_H_from_old=ids(new["H"]-net["H"]),
                missing_N=ids(net["N"]-new["N"]),missing_H=ids(net["H"]-new["H"]),
                new_mixed=[origin(k) for k in sorted(new["N"]-net["N"])])
    counts=Counter()
    for t in near["checked"]:
        counts["genuine_strict"]+=int(t["strict_token"] or t["strict_factor"])
        counts["both_strict"]+=int(t["strict_token"] and t["strict_factor"])
    for k in ("strict40","strict44","beyond","groups","gain"):
        counts[k]=sum(v.get(k,0) for v in panel["summary"]["parts"].values())
    counts["different_triggered_inputs"]=len(exposures)
    counts["N_only_models"]=len({s for s,x in net["N"]-net["H"]})
    counts["methods"]=len(names)
    return dict(files={p.name:sha(p.read_bytes()) for p in (*inputs,Path(__file__))},
                paired=checks,scores=summaries,frontier=fronts,counts=counts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    result=run()
    output("support.json",result,args.write)
    print(result["counts"],result["frontier"]["new_mixed"])
