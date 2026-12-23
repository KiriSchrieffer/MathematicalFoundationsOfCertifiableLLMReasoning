"""Read-path check for the label-free short-domain calculation in a clean process.

Guards ordinary Python opens under results directories. Not an OS sandbox or
a proof of memory independence. Compiler and native dependencies are trusted.
"""
import sys,os,re
from pathlib import Path
from collections import Counter
from hashlib import sha256

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/"results"
OLD=BASE.parent/"phase3e2"/"results"
PATTERNS=(
    (OLD,r"confirm_v1/training/[45]-64/6[12][0-9]{3}/(?:model\.npz|training\.json)","training"),
    (OLD,r"confirm_v1/proof/[45]-64/6[12][0-9]{3}/orders/(?:seal\.json|q[0-9]+\.gz)","orders"),
    (DATA,r"profiles/6[12][0-9]{3}\.gz","profiles"),
    (DATA,r"bracket/short/6[12][0-9]{3}\.gz","reverse_masks"),
    (DATA,r"bracket/models/6[12][0-9]{3}\.json","primal"),
    (DATA,r"supports/(?:signs\.gz|summary\.json)","support_replay"),
    (DATA,r"refinement/(?:proofs\.gz|summary\.json)","proof_replay"),
)


def category(path):
    for base,pattern,name in PATTERNS:
        if path.is_relative_to(base) and re.fullmatch(pattern,path.relative_to(base).as_posix()):
            return name
    return None


def run():
    totals=Counter()
    files=set()
    def observe(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)):return
        name=os.fsdecode(args[0])
        if "results" not in name.lower():return
        path=Path(name).resolve()
        if not path.is_relative_to(BASE.parent) or "results" not in path.parts:return
        kind=category(path)
        if not kind or (args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT)):
            raise PermissionError("unapproved result path: "+str(path))
        totals[kind]+=1
        files.add(path.relative_to(BASE.parent).as_posix())
    sys.addaudithook(observe)
    for e in (OLD/"confirm_v1/proof/4-64/61001/fail.npy",DATA/"optimal/roots.gz",
              DATA/"short_audit/models.csv",DATA/"attainable/models.csv",DATA/"refinement/crosscheck.json"):
        try:observe("open",(str(e),"r",os.O_RDONLY))
        except PermissionError:continue
        raise RuntimeError("path boundary ineffective")
    from . import supports,refinement,planning,profiles
    from .base import build,cohort,need
    import psutil
    proc=psutil.Process()
    proc.cpu_affinity([proc.cpu_affinity()[-1]])
    cases=[e for e in cohort(enrollment_only=True) if e["shape"] in ("4-64","5-64")]
    need(len(cases)==128,"sample")
    total=0
    with build() as lib:
        for i,e in enumerate(cases,1):
            planning.solve(e,lib,False)
            total+=profiles.getprofiles(lib,e,False)
            if i%32==0:print(i,"bounded,",total,"residuals",flush=True)
    need(total==256,"residuals")
    supports.run(False)
    refinement.run(False)
    if set(totals)!={t[2] for t in PATTERNS}:raise RuntimeError("missing expected data access")
    print("python opens",dict(totals),"distinct",len(files),
          "path digest",sha256("\n".join(sorted(files)).encode()).hexdigest())


if __name__=="__main__":run()
