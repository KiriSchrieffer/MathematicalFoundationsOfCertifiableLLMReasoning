"""Audit saved decisions, reconstruction domains and failure sets. No pilot is overwritten."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np
from .run import HERE, ALL, SEEDS, digest, hashes, r_signs, canonical
from . import layout, analysis
from ..phase3c.checker import require

BASE=HERE/"results"
F=("F1","F2","F3","F4")


def read(name):
    return json.loads((BASE/name).read_text("utf8"))


def combine():
    near=read("near.json")
    tail=read("tail.json")
    for name,h in tail["sources"].items():
        require(digest(HERE/name)==h,"tail input changed")
    require(tail["summary"]["inputs"]==near["total"]["inputs"] and
            tail["summary"]["original_F4"]==near["total"]["F4_pass"],"diagnostic population")
    for name,h in near["sources"].items():
        require(digest(HERE/name)==h, "near input changed")
    total=64**4*len(SEEDS)
    data={}
    adaptive=[]
    times={p:{m:[] for m in F} for p in ALL}
    for seed in SEEDS:
        paired=read(f"paired-{seed}.json")
        require(paired["sources"]==hashes(), "source drift")
        zfile=BASE/f"groups-{seed}.npz"
        require(digest(zfile)==paired["npz_sha256"],"ledger digest")
        outcomes={}
        with np.load(zfile,allow_pickle=False) as z:
            for p in ALL:
                rows=layout.rows(seed,p)
                stats=paired["results"][p]
                require(stats["layout_sha256"]==sha256(canonical(rows)).hexdigest(), "layout digest")
                pop=z[p+"pop"]
                require(np.array_equal([layout.cardinality(g) for g in rows],pop[:,0]),"group sizes")
                require(int(pop[:,1].sum())==stats["branches"],"branches")
                flags={"R":r_signs(seed,p,rows)}
                for method in F:
                    flags[method]=(z[p+method]>0).astype(int)
                    met=stats["methods"][method]
                    require(met["paired_s"]<=300 and paired["peak_bytes"]<=4*1024**3,"resource budget")
                    times[p][method].append([met["warm_median_s"],met["paired_s"]])
                diff=z[p+"F4"]-z[p+"F3"]
                require(diff.min()>=0,"domination violation")
                require(int((diff>200).sum())==stats["tightness"]["beyond_grid_error"],"gap count")
                require(all(np.array_equal(flags[m], flags["F4"]) for m in F),"primary outcome changed")
                outcomes[p]=rows,flags
        require(analysis.analyse(seed,outcomes)==paired["comparison"], "F0 membership audit")
        extra=read(f"extra-{seed}.json")
        require(digest(BASE/f"extra-{seed}.npz")==extra["ledger_sha256"],"additional ledger")
        require(all(h==digest(HERE/name) for name,h in extra["source"].items()),"refinement sources")
        fast=read(f"fast-{seed}.json")
        require(fast["sha256"]==digest(HERE/"fast.py") and fast["matched_all_bounds"] and
                fast["exact_set_equality"],"accelerated path changed")
        adaptive.append(extra["levels"])
        data[seed]=paired
    summaries={}
    for p in (*ALL,"combined","expanded"):
        cells=[a["comparison"][p] for a in data.values()]
        def total_for(key):
            return sum(a[key] for a in cells)
        r_inputs=sum(a["methods"]["R"]["inputs"] for a in cells)
        f_inputs=sum(a["methods"]["F4"]["inputs"] for a in cells)
        overlap=sum(a["methods"]["F4"]["real_overlap"] for a in cells)
        bins=np.sum([a["methods"]["F4"]["accepted_bins"] for a in cells],axis=0).tolist()
        require(bins[0]==0,"false acceptance")
        summaries[p]=dict(domain=total_for("inputs"),groups=total_for("groups"),strict=total_for("f0_correct"),
             pure_ceiling=total_for("f0_pure_ceiling"),R=r_inputs,all_four=f_inputs,overlap=overlap,
             low_positive=sum(bins[1:5]),bins=bins,
             macro_retention=sum(a["methods"]["F4"]["retention"] for a in cells)/len(cells),
             percent_of_total=100*f_inputs/total)
        if p in ALL:
            group=[a["results"][p] for a in data.values()]
            summaries[p].update(strict_delta_groups=sum(s["tightness"]["beyond_grid_error"] for s in group),
                border=sum(len(s["tightness"]["possible_border"][m]) for m in F[2:] for s in group),
                branches=sum(s["branches"] for s in group),
                timings={m:[median(x) for x in zip(*times[p][m])] for m in F},
                oracle_values=sum(s["oracle"]["checked_rival_bounds"] for s in group))
    extra=[]
    for depth,samples in enumerate(zip(*adaptive,strict=True)):
        counts=np.sum([s["certified"] for s in samples],axis=0)
        bins=np.sum([s["bins"][3] for s in samples],axis=0).tolist()
        require(not bins[0] and not any(s["f4_over_f3"] for s in samples),"additional comparison")
        overall=counts+summaries["in"]["all_four"]
        extra.append(dict(depth=depth,outer_inputs=counts.tolist(),total_inputs=overall.tolist(),
                          F4_pct=100*int(overall[3])/total, F4_positive_low=sum(bins[1:5]), F4_bins=bins,
                          singletons_direct=sum(s["direct_singleton_f4"] for s in samples),
                          nonempty_cells=sum(s["nonempty"] for s in samples)))
    return dict(seeds=SEEDS,domain=total,summary=summaries,additional=extra,pointwise_diagnostic=near["total"],
                tail_diagnostic=tail["summary"],
                evidence={p.name:digest(p) for p in sorted(BASE.iterdir()) if p.name!="summary.json" and p.is_file()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=combine()
    if args.write:
        with (BASE/"summary.json").open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2)
    else:
        require(canonical(result)==canonical(read("summary.json")),"summary drift")
    print(json.dumps({k:v for k,v in result.items() if k!="evidence"},indent=2))
