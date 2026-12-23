"""Independent MPFR checks and comparisons with the older projection code."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"

from contextlib import contextmanager
from pathlib import Path
import ctypes as ct
import argparse
from hashlib import sha256
import json
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .. import accelerated
from ...phase3d import coeff
from ...phase3d2 import cells
from ...phase3c import arithmetic,checker

require=checker.require
HERE=Path(__file__).resolve().parent
Q=1<<44
I=arithmetic.ONE


@contextmanager
def independent():
    with TemporaryDirectory() as folder:
        dest=Path(folder)/("verify.dll" if os.name=="nt" else "verify.so")
        flags=["-std=c++17","-O2","-shared","-fno-fast-math","-ffp-contract=off",
               "-static" if os.name=="nt" else "-fPIC"]
        subprocess.run(["g++",*flags,str(HERE/"mpfr_check.cpp"),"-o",str(dest),
                        "-lmpfr","-lgmp"],check=True)
        ref=ct.CDLL(str(dest))
        i=ct.c_int
        u64=np.ctypeslib.ndpointer(dtype=np.uint64,flags="C_CONTIGUOUS")
        u32=np.ctypeslib.ndpointer(dtype=np.uint32,flags="C_CONTIGUOUS")
        ref.reference.argtypes=[u64,i,u32,i]
        ref.grid_check.argtypes=[u64,i]
        ref.reference.restype=ref.grid_check.restype=i
        ref.rev.restype=ct.c_char_p
        try:
            yield ref
        finally:
            if os.name=="nt":
                import _ctypes
                _ctypes.FreeLibrary(ref._handle)


def samples(lib,ref):
    rng=np.random.Generator(np.random.PCG64(1222))
    grid=accelerated.grid()
    require(ref.grid_check(grid,len(grid))==-1,"coefficient enclosure too narrow")
    checks=misses=0
    for p in range(5,59):
        bound=min(2**63-1,160<<p)
        arr=rng.integers(0,bound,2048,dtype=np.uint64)
        # Grid knots, ties to rounding of the gap, subnormal output transitions.
        sweep={0,1,2**63-1}
        for i in range(4801):
            v=i<<(p-5)
            if v<2**63:
                sweep.update((max(0,v-1),v,min(v+1,2**63-1)))
        for i in range(24,63):
            h=1<<(i-24)
            for x in (1<<i,(1<<i)+2*h):
                sweep.update((x+h-1,x+h,x+h+1))
        for y in np.linspace(86,106,2048):
            if y*2**p<2**63-2:
                sweep.add(int(y*2**p))
        arr=np.ascontiguousarray(np.unique(np.concatenate((arr,np.array(sorted(sweep),np.uint64)))))
        got=np.empty(len(arr),dtype=np.uint32)
        expected=np.empty_like(got)
        count=lib.gap_batch(grid,arr,p,got,len(arr))
        require(ref.reference(arr,p,expected,len(arr))==-1,"indeterminate independent oracle")
        missing=np.flatnonzero(got>accelerated.SWITCH)
        require(len(missing)==count,"miss count")
        for i in missing.tolist():
            arg=arithmetic.rn(-int(arr[i])<<(149-p))
            val=arithmetic.exp_neg(arg)
            got[i]=accelerated.rebuild._payload(val)
        require(np.array_equal(got,expected),f"exponential disagreement at p={p}")
        checks+=len(arr)
        misses+=count
    return dict(grid_cases=len(grid),gap_cases=checks,misses=misses)


def model(lib,ref,seed):
    w=checker.load_official(seed)
    roots,ev,stats=accelerated.bulk(w,lib)
    stored=json.loads((HERE.parents[1]/"phase3d2"/"results"/f"fresh-{seed}.json").read_bytes())["evidence"]
    require(stats["mask_sha256"]==stored["mask_sha256"] and
            stats["initial_sha256"]==stored["initial_sha256"] and
            sha256(accelerated.experiment.wire(roots)).hexdigest()==stored["root_sha256"],
            "changed domain or initial result")
    valid=[]
    for a in ev.scores:
        valid.extend(x & -x for x in a if x)
    p=max(5,149-(min(valid).bit_length()-1))
    require(p<=58,"outside native comparison domain")
    edges=0
    for q in range(64):
        ranks,slots=np.where(ev.ready[q]==2)
        nums=np.array([(ev.unique[q][r]-ev.scores[q][s])>>(149-p)
                       for r,s in zip(ranks.tolist(),slots.tolist(),strict=True)],np.uint64)
        ref_out=np.empty(len(nums),dtype=np.uint32)
        require(ref.reference(nums,p,ref_out,len(nums))==-1,"ambiguous oracle")
        require(np.array_equal(ref_out,ev.codes[q,ranks,slots]),"score exponential bits")
        exact=ref_out.view(np.float32).astype(np.float64)*Q
        require(np.array_equal(np.floor(exact),ev.bounds[q,ranks,slots,0]) and
                np.array_equal(np.ceil(exact),ev.bounds[q,ranks,slots,1]),"directed weight")
        edges+=len(nums)
    require(edges==stats["exp_pairs"],"wrong active pair count")
    old=coeff.coefficients(w)
    projected=0
    for i,key in enumerate(("a","b","C","E"),3):
        require(np.array_equal(ev.tables[i],old[key]),f"{key} mismatch")
        projected+=old[key].size
    groups,lower,signal,reverse=accelerated.local_cells(roots,ev)
    flat={}
    for root,axes,ids,m in groups:
        q=axes[-1][0]
        scores=old["scores"][q]
        M=max(max(row[t] for t in opts) for row,opts in zip(scores,axes,strict=True))
        for i,(opts,refs) in enumerate(zip(axes,ids,strict=True)):
            for t,key in zip(opts,refs,strict=True):
                value=(q,m,M,i,t)
                require(flat.setdefault(key,value)==value,"edge ID reuse")
    require(len(flat)==len(lower),"edge cardinality")
    keys=[flat[i] for i in range(len(flat))]
    if keys:
        f,g=cells.edge_table(keys,old)
        require(np.array_equal(f,lower) and np.array_equal(g,signal),"edge comparison failed")
    for key,(q,m,M,i,t) in enumerate(keys):
        s=old["scores"][q][i][t]
        h=arithmetic.exp_neg(arithmetic.rn(s-M))
        hl,hu=h>>105,(h+(1<<105)-1)>>105
        n=(3,3,2,1)[i]
        dl=(Q*((1<<24)-1)**n)//(1<<24*n)
        dh=(Q*((1<<24)+1)**n+(1<<24*n)-1)//(1<<24*n)
        a=old["a"][q,:,m].astype(object)-old["C"][q,:,m]
        b=old["b"][:,i,t,m].astype(object)-old["E"][:,i,t,m]
        v=np.minimum(a*dl,a*dh)//Q+b
        expected=np.asarray(np.minimum(v*hl,v*hu)//Q,np.int64)
        require(np.array_equal(expected,reverse[key]),"reversed edge")
    return dict(seed=seed,exp_pairs=edges,p=p,unresolved=stats["fallback"],
                projected_values=projected,local_edges=len(keys),local_atomic_values=3*64*len(keys),
                prior=stats["certified"],native=stats["native"])


def run():
    paths=(HERE/"mpfr_check.cpp",Path(__file__),HERE.parent/"native.cpp",HERE.parent/"accelerated.py",
           Path(coeff.__file__),Path(cells.__file__),Path(arithmetic.__file__))
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in paths}
    with accelerated.build() as lib, independent() as ref:
        meta=samples(lib,ref)
        print(meta,flush=True)
        rows=[]
        for seed in (123,17194,1951):
            rows.append(model(lib,ref,seed))
            print(rows[-1],flush=True)
        version=ref.rev().decode()
    require(hashes=={p.name:sha256(p.read_bytes()).hexdigest() for p in paths},"source changed")
    return dict(hashes=hashes,mpfr=version,stress=meta,models=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=HERE/"results"/"native_audit.json")
    out=p.parse_args().out
    require(not out.exists(),"choose a new output path")
    data=run()
    with out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,indent=2)
