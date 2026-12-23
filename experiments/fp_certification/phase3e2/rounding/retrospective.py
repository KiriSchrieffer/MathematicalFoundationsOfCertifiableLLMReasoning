"""All previously tested short models, never used as a new confirmatory panel."""
from . import cells
from ..scripts import paired
from ..scripts.restore import digest
from ..pipeline import require,wire,write
from ..trial.config import read
from ..scale import engine
from collections import Counter
import psutil
from time import perf_counter
from pathlib import Path

OUT=cells.HERE/"old_v1"


def plan():
    return dict(method={k:digest(cells.HERE/k) for k in ("__init__.py","cells.py","grid.py","transfer.py",
                                                    "stress.json","retrospective.py")},
                dependencies=digest(cells.HERE.parent/"configs/PROSPECTIVE.lock.json"),
                scope=[["five",n] for n in sorted(map(int,engine.manifest("5-64")))[:10]]+
                      [list(x) for x in paired.paths()])


def main():
    psutil.Process().cpu_affinity([19])
    initial=plan()
    if not (OUT/"plan.json").exists():write(OUT/"plan.json",wire(initial))
    require(read(OUT/"plan.json")==initial,"design changed")
    totals={}
    events=[]
    with cells.fast.build(columns=True,standalone=True,gate=True) as lib:
        for panel,seed in initial["scope"]:
            folder=OUT/panel/str(seed)
            if not (folder/"checked.json").is_file():
                require(not folder.exists(),"partial")
                start=perf_counter()
                w,archive=engine.weights("5-64",seed) if panel=="five" else paired.source(panel,seed)()
                data=cells.seal(folder/"claims.json",lib,w)
                stats=cells.audit(w,data)
                write(folder/"checked.json",wire(dict(source=archive,claims=digest(folder/"claims.json"),
                   stats=stats,census=data["counts"],elapsed=perf_counter()-start)))
            audit=read(folder/"checked.json")
            require(audit["claims"]==digest(folder/"claims.json"),"claim changed")
            totals.setdefault(panel,Counter()).update(audit["stats"])
            events.append(dict(panel=panel,seed=seed,checksum=digest(folder/"checked.json")))
            print(panel,seed,audit["census"].get("blocks",0),round(audit["elapsed"],2),flush=True)
    require(plan()==initial,"script drift")
    obj=dict(events=events,totals=totals)
    if not (OUT/"catalog.json").exists():write(OUT/"catalog.json",wire(obj))
    else:require(obj==read(OUT/"catalog.json"),"receipt")


if __name__=="__main__":main()
