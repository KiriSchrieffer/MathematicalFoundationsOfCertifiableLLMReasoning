"""Local end-of-stage integrity inventory. No publication or upload."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from datetime import datetime,timezone
import json,sys,argparse

BASE=Path(__file__).resolve().parents[1]
ARCHIVE=BASE/"INVENTORY.json"
MANDATORY=("README.md","GOALS.md","PROGRESS.md","THEORY.md","PROOFS.md","COUNTEREXAMPLES.md",
           "LITERATURE.md","EXPERIMENTS.md","FAILURES.md","ORIGINALITY.md","FINAL_REPORT.md",
           "OPEN_PROBLEMS.md","REPLAY.md","atlas.html","analysis/cohorts.json","residue/test/summary.json",
           "pairing/validation/summary.json","weighted_trial/validation/summary.json",
           *("logs/validation_"+key+".json" for key in ("sources","main","other","math","final")))


def file_id(path):
    h=sha256()
    with path.open("rb") as f:
        while chunk:=f.read(1<<20):
            h.update(chunk)
    return h.hexdigest()


def records():
    data={}
    sections={}
    for p in sorted(BASE.rglob("*")):
        key=p.relative_to(BASE)
        if "__pycache__" in key.parts or ".pytest_cache" in key.parts or p.suffix in (".pyc",".pyo") or p==ARCHIVE:
            continue
        if p.is_symlink():raise ValueError("unexpected symlink "+str(key))
        if not p.is_file():continue
        if p.name.endswith(".part"):raise ValueError("incomplete item "+str(key))
        group=key.parts[0] if len(key.parts)>1 else "."
        unit=sections.setdefault(group,dict(files=0,bytes=0))
        n=p.stat().st_size
        s=file_id(p)
        data[key.as_posix()]=[n,s]
        unit["bytes"]+=n
        unit["files"]+=1
    return dict(stage="Phase 3E.2",algorithm="SHA256",files=len(data),
                bytes=sum(v["bytes"] for v in sections.values()),sections=sections,
                omissions=["INVENTORY.json","__pycache__/",".pytest_cache/","*.pyc","*.pyo"],
                objects=data)


def main(save):
    lost=[name for name in MANDATORY if not (BASE/name).is_file()]
    if lost:raise ValueError("missing mandatory records "+str(lost))
    if save:
        if ARCHIVE.exists():raise FileExistsError(ARCHIVE)
        data=records()
        temp=ARCHIVE.with_suffix(".json.part")
        with temp.open("xb") as stream:
            stream.write(json.dumps(data,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode("utf-8"))
        temp.rename(ARCHIVE)
    else:
        original=json.loads(ARCHIVE.read_bytes())
        data=records()
        if original!=data:
            a=original["objects"]
            b=data["objects"]
            delta=sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))
            raise ValueError((len(delta),delta[:15]))
    print("files",data["files"],"bytes",data["bytes"],"inventory sha256",file_id(ARCHIVE))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--save",action="store_true")
    main(parser.parse_args().save)
