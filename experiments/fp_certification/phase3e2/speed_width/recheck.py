"""Read-only release validation and optional timing rehearsal in an unused folder."""
from argparse import ArgumentParser
from collections import Counter
import json
import re
from statistics import median
import subprocess
import sys

import psutil

from . import audit,containment,model,oracle,reduction,report,run
from ..pipeline import require


def seal(path,expected):
    return json.loads(audit.bound(path,expected))


def verify():
    report.report(False)
    require(run.digest(run.OUT/"complete.json")==reduction.PARENT,"primary trial changed")
    base=reduction.OUT
    reduced=json.loads((base/"complete.json").read_bytes())
    setup=seal(base/"plan.json",reduced["plan"])
    compiled=seal(base/"build.json",reduced["build"])
    require(setup["program"]==run.digest(reduction.__file__) and setup["parent"]==reduction.PARENT
            and setup["cpu"]==6,"reduction provenance")
    records=reduced["results"]
    require([r["seed"] for r in records]==[s for s,_ in model.roster()],"reduction membership")
    medians={k:median(r[k] for r in records) for k in reduced["medians"]}
    require(medians==reduced["medians"],"reduction medians")
    for item in records:
        p=base/str(item["seed"])
        measured=seal(p/"measured.json",item["measure"])
        before=seal(p/"seal.json",item["seal"])
        require(run.digest(p/"timed.gz")==run.digest(p/"sealed.gz")==item["packet"],"packet corruption")
        require(before["report"]["identity"]==measured["measured"]["identity"] and
                before["ids"]==measured["raw"]==measured["oracle"]["ids"] and
                measured["mapping"]["effective_width"]==32 and measured["mapping"]["query_factor"]==2,
                "decision drift")
        require(measured["mapping"]==before["mapping"][0]["link"] and
                all(x["link"]==measured["mapping"] for x in measured["trace"]),"reduction trace")
        for d in (32,128):
            old=json.loads((run.OUT/f"{item['seed']}-64-{d}"/"measured.json").read_bytes())
            require(old["oracle"]["raw_ids"]==measured["raw"],"reduction changed accepted set")
            wanted=measured["mapping"]["wide_weights"] if d==128 else measured["measured"]["header"]["weights"]
            require(old["measured"]["header"]["weights"]==wanted,"inverse transform")
    data=json.loads((run.OUT/"containment.json").read_bytes())
    require(data["source"]==run.digest(containment.__file__) and data["primary"]==reduction.PARENT,
            "containment binding")
    totals=Counter()
    for r in data["records"]:
        case=r["width"]
        require(case["new_band"]==case["old_band"]+case["lost_forward"]+case["lost_reverse"]
                and case["old_active"]<=case["new_active"] and case["old_gate"]>=case["new_gate"],
                "directional check")
        totals.update(case)
    print("width",dict(totals))
    print("reduction",medians)
    manifest=run.HERE/"release.json"
    if manifest.exists():
        ledger=json.loads(manifest.read_bytes())
        for name,digest in ledger["files"].items():
            require(run.digest(run.HERE/name)==digest,"changed release member "+name)


def destination(label):
    require(re.fullmatch("replay_[a-zA-Z0-9_-]+",label) is not None,"fresh local name required")
    folder=(run.HERE/"results"/label)
    require(folder.resolve().parent==run.OUT.parent.resolve() and not folder.is_symlink(),"local output root")
    return folder


def rehearsal(label,smoke=False):
    psutil.Process().cpu_affinity([run.CPU])
    target=destination(label)
    target.mkdir(exist_ok=False)
    design=run.design()
    run.write(target/"plan.json",design)
    records=[]
    with oracle.build() as ref:
        run.write(target/"oracle_build.json",ref.build_info)
        for i,job in enumerate(design["jobs"][:1] if smoke else design["jobs"]):
            new=target/job["label"]
            old=run.OUT/job["label"]
            new.mkdir()
            args=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.speed_width.recheck",
                    "--worker",label,str(i),ref._name]
            with (new/"stdout.log").open("xb") as stream:
                subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,check=True)
            require(run.digest(new/"failed.npy")==run.digest(old/"failed.npy"),"ID mismatch")
            a,b=[json.loads((root/"measured.json").read_bytes()) for root in (new,old)]
            require(a["measured"]["identity"]==b["measured"]["identity"],"proof mismatch")
            records.append((job["label"],run.digest(new/"checked.json")))
            print(job["label"],"OK",flush=True)
    run.write(target/"report.json",dict(smoke=smoke,jobs=records))


if __name__=="__main__":
    parser=ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--replay")
    group.add_argument("--smoke")
    group.add_argument("--worker",nargs=3)
    args=parser.parse_args()
    if args.worker:
        label,pos,path=args.worker
        run.OUT=destination(label)
        run.worker(int(pos),path)
    elif args.replay or args.smoke:
        rehearsal(args.replay or args.smoke,bool(args.smoke))
    else:
        psutil.Process().cpu_affinity([22])
        verify()
