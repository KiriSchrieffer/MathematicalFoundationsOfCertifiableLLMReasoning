"""Fingerprint the closed run. Receipts contain the individual tree digests."""
import argparse
from pathlib import Path
from hashlib import sha256
import json
from .worker import frozen, EXPECTED, HERE, ROOT, require, read

ARCHIVE=HERE/"release.json"


def file_digest(f):
    h=sha256()
    with f.open("rb") as source:
        for chunk in iter(lambda:source.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def gather():
    plan=frozen()
    r=read(ROOT/"integrity.json")
    require(r["status"]=="passed" and r["counts"]==dict(verified=183),"unverified batch")
    report=read(HERE/"report"/"summary.json")
    for label,source in (("official","official"),("independent148","official_excluding_development"),
                          ("development","development"),("prospective","prospective")):
        x=report["cohorts"][label]
        y=r["cohorts"][source]
        require(x["missing"]==0 and all(x["totals"][k]==y[key] for k,key in
                  (("strict","strict"),("domain","domain"),("signal_H","signal_half"),
                   ("signal_F4","signal_base"),("middle_H","middle_half"),("false_accepted","false_accepted"))),
                "audited totals disagree")
    for panel in ("official","prospective"):
        for s in plan[panel]:
            require(read(ROOT/"controls"/panel/f"{s}.json")["status"]=="checked","missing control")
    data={f.relative_to(HERE).as_posix():file_digest(f) for f in sorted(HERE.rglob("*"))
          if f.is_file() and f!=ARCHIVE and "__pycache__" not in f.parts and f.suffix!=".pyc"}
    return dict(snapshot=EXPECTED,files=len(data),sha256=data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    args=p.parse_args()
    if args.create:
        with ARCHIVE.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(gather(),f,indent=2)
    require(gather()==read(ARCHIVE),"release changed")
    print(file_digest(ARCHIVE),read(ARCHIVE)["files"],"files verified")
