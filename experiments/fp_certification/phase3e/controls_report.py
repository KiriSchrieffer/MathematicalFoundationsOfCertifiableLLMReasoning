"""Disjoint historical comparisons. No outcome from here modifies the primary study."""
from statistics import mean,median
import numpy as np
from .worker import ROOT,HERE,read,lock,require,frozen,DOMAIN,EXPECTED
from .report import write_table,PARTS
from .mechanism import witnesses,PARTS as PARTITIONS
import json


def table(panel,seed):
    p=ROOT/panel/str(seed)
    path=ROOT/"controls"/panel/f"{seed}.json"
    doc=read(path)
    base=read(p/"seal.json")["production"]
    baseline=read(p/"assessment.json")
    require(doc["seed"]==seed and doc["cohort"]==panel and doc["version"]==EXPECTED
            and doc["status"]=="checked","control receipt")
    require(doc["source_sha256"]==lock.digest(HERE/"mechanism.py"),"control source")
    require(doc["mask_sha256"]==base["common"]["mask_sha256"] and
            doc["weight_sha256"]==base["weights"],"model/partition")
    out=[]
    for name in PARTITIONS:
        sub=doc["partitions"][name]
        methods=sub["methods"]
        w=witnesses(sub)
        require(len(w)==methods["R"]["negative"] and len(np.unique(w[:,0]))==len(w)
                and np.all(w[:,0]<sub["groups"]) and np.all(w[:,1]<DOMAIN)
                and np.all(w[:,2]<64),"witness count")
        r=dict(cohort=panel,seed=seed,partition=name,groups=sub["groups"],inputs=sub["inputs"],
               branches=sub["branches"],f0_pure=sub["full_correct_ceiling"],
               R=methods["R"]["inputs"],R_f0_failures=methods["R"]["f0_failure_overlap"],
               unresolved=methods["R"]["unresolved"],unresolved_inputs=methods["R"]["unresolved_inputs"],
               R_witnesses=len(w),seconds_all=doc["seconds"],sha256=lock.digest(path))
        for method in ("F1","F2","F3","F4"):
            rec=methods[method]
            require(not rec["f0_failure_overlap"] and rec["inputs"]<=r["f0_pure"],"counterexample")
            r[method]=rec["inputs"]
            for k in ("real_overlap","real_missed","real_excess","low"):
                r[method+"_"+k]=rec[k]
        r.update(sub["F4_vs_F3"])
        require(r["F4"]-r["F3"]==r["gained"]-r["lost"] and r["lost"]==0,"F4 vs F3")
        out.append(r)
    part={x["partition"]:x for x in out}
    require(part["in"]["inputs"]+part["out"]["inputs"]==part["full"]["inputs"]==DOMAIN,"domain")
    require(part["refine"]["inputs"]==part["out"]["inputs"],"refinement changed population")
    require(part["in"]["F4"]+part["refine"]["F4"]+sum(x["accepted"] for x in base["common"]["levels"])==
            baseline["prior"],"F4 replay disagreement")
    return out


def summarize(rows):
    keys=("inputs","groups","branches","R","F1","F2","F3","F4","R_f0_failures","f0_pure",
          "R_witnesses","unresolved","unresolved_inputs","gained","lost","tighter","beyond_grid_error",
          "F4_real_missed","F4_real_excess","F4_real_overlap")
    sums={k:sum(r[k] for r in rows) for k in keys}
    ratio=[r["F4_real_overlap"]/r["R"] for r in rows if r["R"]]
    return dict(models=len(rows),**sums,retention_mean=mean(ratio) if ratio else None,
                undefined=len(rows)-len(ratio),seconds_all_median=median(r["seconds_all"] for r in rows))


def build():
    cohort=frozen()
    require(all(lock.digest(HERE/f)==h for f,h in read(ROOT/"controls"/"sources.json").items()),"control files")
    rows=[row for panel in ("official","prospective") for s in cohort[panel] for row in table(panel,s)]
    doc={}
    for label in PARTS:
        panel="prospective" if label=="prospective" else "official"
        seeds=set(cohort["official_excluding_development" if label=="independent148" else label])
        sub=[x for x in rows if x["cohort"]==panel and x["seed"] in seeds]
        doc[label]={key:summarize([x for x in sub if x["partition"]==key]) for key in PARTITIONS}
    return rows,doc


if __name__=="__main__":
    rows,stats=build()
    dest=HERE/"report"
    dest.mkdir(exist_ok=True)
    write_table(dest/"controls.csv",rows)
    (dest/"controls.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n","utf8")
    for p in PARTS:
        print(p,[(part,a["F4"],a["gained"],a["lost"],a["unresolved"]) for part,a in stats[p].items()])
