"""Read-only recovery and finite-domain ceiling check. No training, no benchmark selection."""
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import argparse

ROOT=Path(__file__).resolve().parents[1]
FP=ROOT.parent
WORK=FP.parents[1]
OLD=FP/"phase3e"
FILES={"phase3d2/freeze.json":"07d2cd99273cd0c434e8d6454e32f9b867f437f2408e69cfe6442a5ce7cc9ccb",
       "phase3e/release.json":"6f5208411367ea015c08638277be592757b7a8aeb7299fd99eee80ace627b1ac"}


def digest(p): return sha256(p.read_bytes()).hexdigest()


def verify(test,msg):
    if not test: raise ValueError(msg)


def index():
    logs={}
    for folder in [WORK/"research_knowledge_base",FP.parent/"max_of_k",FP.parent/"gross_reproduction",FP]:
        counts=Counter()
        sources={}
        for p in sorted(folder.rglob("*")):
            if ROOT in p.parents or not p.is_file() or any(c in p.parts for c in ("__pycache__",".venv")):
                continue
            counts[p.suffix]+=1
            if p.suffix.lower() in (".md",".py",".cpp",".jsonl") and "upstream" not in p.parts:
                t=p.read_bytes()
                sources[p.relative_to(WORK).as_posix()]=dict(sha=sha256(t).hexdigest(),lines=t.count(b"\n"))
        logs[folder.name]=dict(files=sum(counts.values()),source_files=len(sources),source_index=sources)
    return logs


def caps():
    rows=list(csv.DictReader((OLD/"report/models.csv").open(encoding="utf-8-sig")))
    labels=list(csv.DictReader((OLD/"report/missed_inputs.csv").open(encoding="utf-8-sig")))
    verify(len(rows)==183 and len(labels)==517,"prior population")
    classes={"official":rows[:151],"prospective":rows[151:],"all":rows}
    output={}
    for category,group in classes.items():
        verify(all(x["cohort"]==category or category=="all" for x in group),"cohort")
        dom=sum(int(x["domain"]) for x in group)
        correct=sum(int(x["strict"]) for x in group)
        bounds={}
        for col in ("prior","signal_H","signal_F4","middle_H","middle_F4"):
            old=sum(int(x[col]) for x in group)
            remain=correct-old
            bounds[col]={"strict_headroom":remain,"max_gain_pp":100*remain/dom,
                         "target_0p1_pp_possible":1000*remain>=dom,
                         "models_with_room":sum(1000*(int(x["strict"])-int(x[col]))>=int(x["domain"]) for x in group)}
        output[category]=dict(n=len(group),domain=dom,strict=correct,rows=bounds)
    return output


def audit():
    for name,expected in FILES.items():verify(digest(FP/name)==expected,name)
    old=json.loads((OLD/"release.json").read_bytes())
    frozen=json.loads((FP/"phase3d2/freeze.json").read_bytes())
    for folder,files in [(OLD,old["sha256"]),(FP/"phase3d2",frozen["sources"]),
                         (FP/"phase3d2/results",frozen["development_evidence"])]:
        for name,h in files.items():verify(digest(folder/name)==h,name)
    return dict(anchors=FILES,reverified=len(old["sha256"]),bounds=caps(),context=index())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--create",action="store_true")
    args=parser.parse_args()
    result=audit()
    path=ROOT/"logs"/"restored.json"
    if args.create:
        path.parent.mkdir(exist_ok=True)
        with path.open("x",encoding="utf8",newline="\n") as f: json.dump(result,f,ensure_ascii=False,indent=2)
    else:
        old=json.loads(path.read_bytes())
        verify(all(old[k]==result[k] for k in ("anchors","reverified","bounds")),"frozen result drift")
    print(result["bounds"])
    print([(k,m["source_files"]) for k,m in result["context"].items()])
