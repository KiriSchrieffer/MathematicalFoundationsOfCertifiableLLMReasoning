"""Recheck the sparse implementation. One invocation, no training or model file access."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import shutil
import subprocess

import numpy as np

from ...fast import engine as e
from . import geometry, series, wirecheck, columns_check, gate_check
from .geometry import check


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FILES=["fast/"+s for s in ("engine.py","box.py","packet.py","propose.cpp","local.hpp","gate.hpp",
       "columns.cpp","columns.py","standalone.py","ids.cpp","interval.cpp")]
FILES += ["verification/sparse.cpp","verification/scale.cpp","verification/gate.hpp","scale/engine.py",
          "scale/scale.cpp","accelerated.py","native.cpp","numerics/terminal.py","pipeline.py",
          "../phase3c/arithmetic.py","../phase3c/checker.py","../phase3d/compare.cpp",
          "../phase3d2/windows.cpp","../phase3d2/rebuild.py","../phase3d/coeff.py"]
FILES += ["verification/sparse_review/"+s for s in ("audit.py","tap.cpp","gate_check.py","series.py",
          "wirecheck.py","columns_check.py","geometry.py")]


def bind():
    return {s:sha256((ROOT/s).read_bytes()).hexdigest() for s in FILES}


def check_codes(lib):
    asm=subprocess.check_output([shutil.which("objdump"),"-d",lib._name],text=True)
    check(not any(term in asm for term in ("vfmadd","vfmsub","vfnmadd","vfnmsub")),"FMA assembly")
    return dict(compiler=lib.meta["compiler"],flags=lib.meta["flags"],
                standalone=lib.meta.get("unit_sha256"),fma=False)


def rows(plain,standalone):
    rng=Random(661295)
    counter=Counter()
    for k,v,q in ((3,2,0),(3,3,1),(4,7,6),(5,8,2),(5,16,1),(5,64,63)):
        for p in (5,9,18,26,42,52,57,58):
            M=min(1<<62,(80<<p))
            scores=np.array([[rng.randrange(-M+1,M) for _ in range(v)] for _ in range(k)],np.int64)
            scores[0,:2]=[-M+1,M-1]
            tables=[]
            for lib in (plain,standalone):
                data=np.zeros((v,k,v,2),np.int64)
                check(lib.weight_row(k,v,q,p,scores,lib.grid,data)==0,"weight status")
                tables.append(data)
            check(np.array_equal(*tables),"standalone weights differ")
            for m in range(q,v):
                peak=max(int(scores[-1,q]),int(np.max(scores[:-1,:m+1])))
                for i in range(k):
                    for token in ([q] if i==k-1 else range(m+1)):
                        gap=peak-int(scores[i,token])
                        series.check_bound(gap,p,*map(int,tables[0][m,i,token]))
                        counter["weights"]+=1
            counter["queries"]+=1
    return dict(counter)


def run():
    before=bind()
    result={}
    with e.build(cached=False,parallel=True) as standard:
        result["standard"]=check_codes(standard)
        result["geometry"]=geometry.run(standard)
        result["wire"]=wirecheck.run(standard)
        result["series"]=series.run(standard)
        with e.build(columns=True,cached=True,parallel=True) as shared:
            result["shared"]=check_codes(shared)
            check(result["geometry"]==geometry.run(shared),"transpose geometry")
            # Header rule differs between shared vs pair mode. Compare all
            # semantic statistics independently of the encoded rule string.
            fresh=wirecheck.run(shared)
            for word in ("fixtures","atoms","replaced_by_singletons","recursive_splits","proved",
                         "refuted","ties","lost_rival","wrong_verdict","scope_invalid","duplicate"):
                check(fresh[word]==result["wire"][word],("cached discrepancy",word))
            result["wire_shared"]=fresh
            result["columns"]=columns_check.run(shared)
            with e.build(columns=True,cached=True,gate=True,parallel=True) as gated:
                result["gated"]=check_codes(gated)
                result["gate"]=gate_check.run(shared,gated)
            with e.build(columns=True,cached=True,gate=True,standalone=True) as standalone:
                result["standalone"]=check_codes(standalone)
                result["standalone_rows"]=rows(shared,standalone)
                check(result["columns"]==columns_check.run(standalone,shared),"standalone column projection")
                check(result["gate"]==gate_check.run(shared,standalone),"standalone gate")
    after=bind()
    check(before==after,("source moved",[s for s in before if before[s]!=after.get(s)]))
    return dict(artifacts=before,checks=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--preview", action="store_true")
    args=parser.parse_args()
    data=run()
    archive=HERE/"results.json"
    if args.write:
        with archive.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    elif not args.preview:
        original=json.loads(archive.read_bytes())
        check(original==data,"source, compiler or test results changed")
    print(json.dumps(data["checks"],indent=2))
