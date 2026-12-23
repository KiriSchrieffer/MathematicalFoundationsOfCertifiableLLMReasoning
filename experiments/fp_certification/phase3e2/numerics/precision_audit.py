"""Post hoc denominator study on every historical Phase 3E signal root.

Use supplied scores as inputs to an exact-weight theorem. No label or
model accuracy is used as an oracle. This code does not write in old runs.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from math import prod
from pathlib import Path

from ...phase3c import arithmetic as fp
from ...phase3c.checker import require
from ...phase3d2.experiment import wire
from ...phase3e.worker import ROOT,load,frozen,read
from . import path_precision as measure, check_path

OUTPUT=Path(__file__).resolve().parent/"results"


def counts():
    return {name:Counter() for name in (*measure.MODES,
        "counts","final_under_abs","prefix_under_abs","ordered_under_abs","any_under_abs")}


def study(job):
    panel,seed=job
    folder=ROOT/panel/str(seed)
    w,sha=load(panel,seed,folder)
    raw=(folder/"signal.json.gz").read_bytes()
    manifest=read(folder/"complete.json")
    require(sha256(raw).hexdigest()==manifest["files"]["signal.json.gz"],"historical hash")
    info=json.loads(gzip.decompress(raw))
    require(info["policy"]=="signal" and info["seed"]==seed and
            info["model_sha256"]==sha256(wire(w)).hexdigest(),"historical identity")
    fp.exp_neg.cache_clear()
    _,scores,_=fp.front(w)
    record=counts()
    samples=[]
    sampled=set()
    for index,(root,depth,axes,passed,combined,pop,_,_) in enumerate(info["records"]):
        if depth:
            break
        require(prod(map(len,axes))==pop and len(axes[-1])==1,"malformed root")
        q=axes[-1][0]
        keys=[[row[t] for t in opts] for opts,row in zip(axes,scores[q],strict=True)]
        M=max(map(max,keys))
        require(M==max(map(min,keys)),"common pivot missing")
        rows=[[fp.exp_neg(fp.rn(a-M)) for a in choices] for choices in keys]
        widths=measure.all_widths(rows)
        require(all(a<=b for a,b in zip(widths,widths[1:])),"not nested")
        require(max(widths)<=152 and 1<=min(widths),"range failure")
        test=record["counts"]
        test["groups"]+=1
        test["inputs"]+=pop
        test["multis"]+=int(pop>1)
        test["multi_inputs"]+=pop if pop>1 else 0
        test["table_terms"]+=sum(map(len,rows))
        test["passed_3e"]+=pop*passed
        test["passed_3e_with_H"]+=pop*combined
        if widths[1]<=24:
            test["zero_loss_prefix_inputs"]+=pop
            test["zero_loss_prefix_multis"]+=int(pop>1)
            test["zero_loss_prefix_multi_inputs"]+=pop if pop>1 else 0
        for name,bits in zip(measure.MODES,widths,strict=True):
            record[name][bits]+=1
            record[name+"_under_abs"][bits]+=pop
        if (widths[1]<=24,pop>1) not in sampled:
            sampled.add((widths[1]<=24,pop>1))
            edges=[(i,i+1,h) for i,choices in enumerate(rows) for h in choices]
            for name,bits in zip(measure.MODES,widths,strict=True):
                cert=measure.certify(len(rows)+1,edges,name)
                require(check_path.verify(len(rows)+1,edges,name,cert),"potential proof")
                require(bits==cert["max_bits"],"Cartesian short form differs")
            samples.append(dict(index=index,widths=widths,inputs=pop))
    seal=read(folder/"seal.json")["production"]
    require(seal["prior"]+record["counts"]["inputs"]==64**4 and
            seal["policies"]["signal"]["levels"][0][0]==record["counts"]["groups"],
            "root population mismatch")
    return dict(cohort=panel,seed=seed,sha256=sha,signal_sha256=manifest["files"]["signal.json.gz"],
                samples=samples,tally=record)


def aggregate(rows):
    out=counts()
    for row in rows:
        for name,counts_ in row["tally"].items():
            out[name].update(counts_)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2,choices=(1,2))
    p.add_argument("--output",type=Path,default=OUTPUT/"precision.json")
    p.add_argument("--development",action="store_true")
    args=p.parse_args()
    require(not args.output.exists(),"output already exists")
    spec=frozen()
    jobs=[(cohort,seed) for cohort in ("official","prospective") for seed in spec[cohort]
          if not args.development or seed in spec["development"]]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,r in enumerate(pool.map(study,jobs),1):
            rows.append(r)
            if i%20==0:
                print(i,flush=True)
    source={p.name:sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path(measure.__file__),Path(check_path.__file__),Path(fp.__file__)]}
    grouped={k:aggregate([r for r in rows if r["cohort"]==k]) for k in ("official","prospective")}
    output=dict(scope="Only historical residual signal roots at depth zero; no new proof decisions.",
        meaning="Mode -> bit width to number of roots. Suffix _under_abs counts inputs instead.",
        source=source,summary=aggregate(rows),by_cohort=grouped,models=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="\n") as file:
        json.dump(output,file,indent=2,sort_keys=True)
        file.write("\n")
    print(output["summary"]["counts"])


if __name__=="__main__":
    main()
