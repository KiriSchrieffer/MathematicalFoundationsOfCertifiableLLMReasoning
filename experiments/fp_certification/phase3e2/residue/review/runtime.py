"""No experiment directories or model loaders."""
from pathlib import Path
from hashlib import sha256
import os
import json
import psutil
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
process=psutil.Process()
if hasattr(process,"cpu_affinity"):
    available=process.cpu_affinity()
    process.cpu_affinity([17 if 17 in available else min(set(available)-{2})])

from .... import preflight as ref
HERE=Path(__file__).resolve().parent
I=ref.ONE
MAX=((1<<24)-1)<<253


def need(flag,label="check failed"):
    if not flag:
        raise ArithmeticError(label)


def hashes(*items):
    paths=[item if type(item) is type(HERE) else Path(item.__file__) for item in items]
    paths+=[Path(__file__),Path(ref.__file__)]
    return {f.relative_to(HERE.parents[2]).as_posix():sha256(f.read_bytes()).hexdigest() for f in paths}


def record(name,doc,write):
    f=HERE/name
    pack=json.loads(json.dumps(doc))
    if write:
        with f.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(pack,stream,indent=2,sort_keys=True)
    elif json.loads(f.read_bytes())!=pack:
        raise ArithmeticError("pinned input or result changed")
    print(name,sha256(f.read_bytes()).hexdigest(),process.cpu_affinity(),flush=True)
