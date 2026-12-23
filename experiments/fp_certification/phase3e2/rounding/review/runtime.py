"""One pinned worker, no numerical backends, no trained-model dependency."""
import os
from pathlib import Path
from hashlib import sha256
import psutil
import json

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
PROCESS=psutil.Process()
if hasattr(PROCESS,"cpu_affinity"):
    cores=PROCESS.cpu_affinity()
    if 17 not in cores and not (set(cores)-{2}):
        raise RuntimeError("no authorized CPU")
    PROCESS.cpu_affinity([17 if 17 in cores else min(set(cores)-{2})])

HERE=Path(__file__).resolve().parent


def digest(paths):
    return {p.relative_to(HERE.parents[2]).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths}


def receipt(name,report,write):
    doc=json.loads(json.dumps(report))
    f=HERE/name
    if write:
        with f.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(doc,stream,sort_keys=True,indent=2)
    elif json.loads(f.read_bytes())!=doc:
        raise ArithmeticError("receipt drift")
    print(name,sha256(f.read_bytes()).hexdigest(),"CPU",PROCESS.cpu_affinity(),flush=True)
