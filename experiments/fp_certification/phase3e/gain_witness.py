"""Post hoc exact audit only for archived F4-over-F3 coverage changes."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..phase3c import arithmetic as fp
from ..phase3c.checker import require
from ..phase3d import near, oracle
from . import mechanism
from .worker import ROOT, load, frozen, read, lock


def corder(x):
    return ((x[0]*64+x[1])*64+x[2])*64+x[3]


def exact_group(model, group, selected, cache, failed, low):
    q,m,n,S,mode,cut,pattern=group
    by_max=defaultdict(list)
    ids=set()
    for x in oracle._members(group):
        index=corder(x)
        require(index not in ids and mechanism._member(group,x),"invalid member enumeration")
        ids.add(index)
        if index not in cache:
            row=model.evaluate(x)
            y=fp.forward(model.w,x)
            require(all(y[m]-y[j]==p[-1] for j,p in row["per_j"].items()),"F0 margin discrepancy")
            require(row["gap"]>0 and index not in failed and
                    ((100*row["gap"]<=fp.ONE)==(index in low)),"F0 ID disagreement")
            cache[index]=row
        row=cache[index]
        by_max[row["M"]].append(row)
    require((len(ids),len(by_max))==tuple(selected[:2]),"branch census mismatch")
    branches=[]
    all_bounds=defaultdict(list)
    for M,rows in sorted(by_max.items()):
        bounds={}
        for j in range(64):
            if j==m:
                continue
            g=min(rows,key=lambda r:r["per_j"][j][0])
            e=max(rows,key=lambda r:r["per_j"][j][1])
            f=min(rows,key=lambda r:r["per_j"][j][2])
            g0=g["per_j"][j][0]
            e0=e["per_j"][j][1]
            f0=f["per_j"][j][2]
            require(g0-e0<=f0,"joint domination")
            bounds[j]=(g0-e0,f0,g0,e0,g,e,f)
            all_bounds[j].append((g0-e0,f0))
        j3,j4=[min(bounds,key=lambda j:bounds[j][k]) for k in (0,1)]
        def detail(j):
            sep,joint,sig,loss,g,e,f=bounds[j]
            return dict(j=j,F3=sep/model.unit,F4=joint/model.unit,
                        numerators=dict(F3=sep,F4=joint,min_signal=sig,max_loss=loss),
                        signal_x=g["x"],loss_x=e["x"],joint_x=f["x"],
                        min_signal=sig/model.unit,max_loss=loss/model.unit,
                        joint_signal=f["per_j"][j][4]/model.unit,
                        joint_loss=f["per_j"][j][5]/model.unit)
        worst=min(rows,key=lambda r:r["gap"])
        branches.append(dict(M=str(Fraction(M,fp.ONE)),size=len(rows),F3=bounds[j3][0]/model.unit,
                             F4=bounds[j4][1]/model.unit,F3_rival=j3,F4_rival=j4,
                             nonpositive_F3_rivals=[j for j,b in bounds.items() if b[0]<=0],
                             directions=[detail(j) for j in sorted({j3,j4}|{j for j,b in bounds.items() if b[0]<=0})],
                             minimum_F0_gap=str(Fraction(worst["gap"],fp.ONE)),min_F0_x=worst["x"],
                             min_F0_rival=worst["rival"]))
    gaps=[]
    summary={}
    for method,offset in (("F3",0),("F4",1)):
        minima={j:min(pair[offset] for pair in vals) for j,vals in all_bounds.items()}
        start=5+64*(2+offset)
        for j,v in minima.items():
            tick=int(selected[start+j])
            gap=(v<<44)-tick*model.unit
            require(0<=gap<=2112*model.unit,"fixed-point projection check failed")
            gaps.append(gap/model.unit)
        j=min(minima,key=minima.get)
        exact=minima[j]
        projected=min(int(selected[start+c]) for c in minima)
        require((exact>0)==(projected>=16)==(method=="F4"),"numerical artifact")
        summary[method]=dict(rival=j,branch=min(range(len(branches)),key=lambda k:all_bounds[j][k][offset]),
                             numerator=exact,weighted=exact/model.unit,ticks44=projected,
                             ticks40=projected>>4)
    return dict(group=group,size=len(ids),low=len(ids&low),members=sorted(ids),
                maximum_projection_loss_ticks44=max(gaps),branches=branches,**summary)


def study(job):
    cohort,seed=job
    p=ROOT/cohort/str(seed)
    path=ROOT/"controls"/cohort/f"{seed}.json"
    control=read(path)
    require(control["source_sha256"]==lock.digest(Path(mechanism.__file__)),"control source")
    complete=read(p/"complete.json")
    for name in ("fail.npy","low.npy","truth.json","seal.json"):
        require(lock.digest(p/name)==complete["files"][name],"audit inputs")
    w,archive=load(cohort,seed,p)
    evidence=read(p/"seal.json")["production"]
    require(archive==evidence["archive"] and mechanism.real_dp._hash(w)==control["weight_sha256"]==evidence["weights"],
            "weight identity")
    mask=mechanism.rebuild._mask(w)
    require(sha256(mask.tobytes()).hexdigest()==control["mask_sha256"]==evidence["common"]["mask_sha256"],"mask")
    groups=mechanism._layout(mask)
    lib,_=mechanism._lib()
    raw,_,_,_=mechanism._prepare(w,[g for name in mechanism.PARTS for g in groups[name]],lib)
    failed=set(np.load(p/"fail.npy",allow_pickle=False).tolist())
    low=set(np.load(p/"low.npy",allow_pickle=False).tolist())
    model=near.Exact(w)
    sections={}
    cache={}
    offset=0
    for part,rows in groups.items():
        mat=raw[offset:offset+len(rows)]
        offset+=len(rows)
        old=control["partitions"][part]
        require(old["groups_sha256"]==mechanism.real_dp._hash(rows),"group list changed")
        digests={}
        verdicts={}
        for k in range(4):
            key=f"F{k+1}"
            sub=mat[:,5+64*k:5+64*(k+1)].copy()
            digest=sha256(np.column_stack((mat[:,:2],sub)).tobytes()).hexdigest()
            require(digest==old["methods"][key]["matrix_sha256"],f"{key} digest mismatch")
            digests[key]=digest
            sub[np.arange(len(rows)),[g[1] for g in rows]]=np.iinfo(np.int64).max
            verdicts[key]=sub.min(axis=1)>=16
        gains=np.flatnonzero(verdicts["F4"]&~verdicts["F3"]).tolist()
        require(not (verdicts["F3"]&~verdicts["F4"]).any(),"lost input")
        witnesses=[]
        for i in gains:
            case=exact_group(model,rows[i],mat[i],cache,failed,low)
            case.update(group_index=i)
            witnesses.append(case)
            print(seed,part,i,case["group"],len(case["branches"]),case["F3"]["weighted"],case["F4"]["weighted"],
                  flush=True)
        require(sum(c["size"] for c in witnesses)==old["F4_vs_F3"]["gained"],"gain mismatch")
        sections[part]=dict(matrix_sha256=digests,gains=witnesses)
    sets={part:{i for g in info["gains"] for i in g["members"]} for part,info in sections.items()}
    return dict(seed=seed,cohort=cohort,controls_digest=lock.digest(path),weight_sha256=evidence["weights"],
                F0_failure_sha256=complete["files"]["fail.npy"],unit_denominator=model.unit,sections=sections,
                full_out_overlap=len(sets["full"]&sets["out"]),unique_model_inputs=len(cache),
                unique_low=len(set(cache)&low),F0_failures=len(set(cache)&failed),
                projection_only=0)


def main():
    jobs=[]
    plan=frozen()
    for panel in ("official","prospective"):
        for seed in plan[panel]:
            result=read(ROOT/"controls"/panel/f"{seed}.json")
            require(result["status"]=="checked","incomplete control")
            if any(any(c["F4_vs_F3"][k] for k in ("gained","lost")) for c in result["partitions"].values()):
                jobs.append((panel,seed))
    with ProcessPoolExecutor(max_workers=2) as pool:
        audit=list(pool.map(study,jobs))
    report=dict(scope="Post hoc exact check of all F4/F3 decision changes. Counts in different partitions overlap.",
                source={k:lock.digest(Path(v)) for k,v in (("script",__file__),("exact",near.__file__),
                                                           ("members",oracle.__file__),("mechanism",mechanism.__file__))},
                models=audit,unique_model_inputs=sum(d["unique_model_inputs"] for d in audit),
                overlap_full_out=sum(d["full_out_overlap"] for d in audit))
    with (ROOT/"gain_witness.json").open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print("unique",report["unique_model_inputs"],"overlap",report["overlap_full_out"])


if __name__=="__main__":
    main()
