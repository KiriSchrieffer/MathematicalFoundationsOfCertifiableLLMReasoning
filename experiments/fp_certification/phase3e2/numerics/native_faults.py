"""Exercise slow paths on deliberately inconclusive or compact-ineligible data."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
from types import SimpleNamespace
import json
import numpy as np
from .. import accelerated
from ...phase3c import arithmetic as fp, checker
from ...phase3d2 import rebuild

require=checker.require
N=193


def toy(lib,magnitude,grid,expected):
    # All 64 query rows have the same two rank values. The only live
    # mark is slot 0 under pivot 1. No official model is altered.
    scores=[[-magnitude]+[0]*(N-1) for _ in range(64)]
    rank=np.ones((64,N),np.int64)
    rank[:,0]=0
    mask=np.zeros((64,N,N),np.uint8)
    mask[:,1,0]=1
    ev=SimpleNamespace(scores=scores,unique=[[-magnitude,0] for _ in range(64)],
                        ready=mask,tables=[rank],bounds=np.zeros(mask.shape+(4,),np.int64),
                        lib=lib)
    with patch.object(accelerated,"grid",lambda:grid):
        accelerated.Evaluator.fill(ev)
    h=fp.exp_neg(-magnitude)
    require(ev.exp_misses==expected,"fallback counter")
    require(np.all(ev.codes[:,1,0]==rebuild._payload(h)),"wrong fallback result")
    require(np.all(ev.bounds[:,1,0,:2]==[h>>105,-((-h)>>105)]),"wrong fallback brackets")
    require(np.all(ev.ready[:,1,0]==2) and np.count_nonzero(ev.ready)==64,"wrong marks")
    return dict(magnitude=magnitude,ready_pairs=64,misses=ev.exp_misses,exp_code=int(ev.codes[0,1,0]))


def run():
    with accelerated.build() as lib:
        grid=accelerated.grid()
        normal=toy(lib,fp.ONE,grid,0)
        widened=grid.copy()
        widened[32,0]=0  # conservative lower bound; cannot resolve the rounding
        slow=toy(lib,fp.ONE,widened,64)
        unsupported=toy(lib,1,grid,64)
        w=checker.load_official(123)
        w["P"][-1][0]=0
        w["E"][0][0]=1
        k=checker.Kernel(w)
        require(accelerated.compact(lib,k) is None,"unsupported projection should decline")
        with patch.object(fp,"_exp_bounds",lambda x,b,n:(0,1<<b)):
            fp.exp_neg.cache_clear()
            try:
                toy(lib,fp.ONE,widened,64)
            except fp.Unresolved:
                pass
            else:
                raise AssertionError("unresolved fallback succeeded")
            finally:
                fp.exp_neg.cache_clear()
    return dict(normal=normal,forced_wide=slow,subnormal_shift=unsupported,
                compact_unsupported="declined",precision_exhaustion="refused",
                sources={name:sha256(Path(path).read_bytes()).hexdigest() for name,path in
                         [("driver",__file__),("native",accelerated.HERE/"native.cpp"),
                          ("accelerated",accelerated.__file__),("arithmetic",fp.__file__)]})


if __name__=="__main__":
    report=run()
    dest=Path(__file__).resolve().parent/"results"/"native_faults.json"
    if dest.exists():
        require(report==json.loads(dest.read_bytes()),"archive mismatch")
    else:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2)
    print(report)
