"""Isolated throughput and conformance measurements on two archived models only."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import shutil
import statistics
import subprocess
from time import perf_counter

import numpy as np

from ...phase3c import arithmetic as fp
from ...phase3c.checker import require
from ..scale.engine import weights
from . import engine as e


def write(file, record):
    file.parent.mkdir(exist_ok=True,parents=True)
    with file.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(record,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")


def verify_front(w, front):
    reference = fp.front(w)
    for expect, actual in zip(reference, front.arrays[:3], strict=True):
        require(np.array_equal(e.as_float(expect),actual),"binary32 front mismatch")
    return sum(a.size for a in front.arrays[:3])


def probes(lib, w, front, variants, cases):
    # Exact all-logit comparison independent of the hardware implementation.
    k = front.k
    raw = sha256()
    for x in cases:
        prefix = 0
        for t in x[:-1]:
            prefix = 64*prefix+t
        p = prefix & -64
        q = x[-1]
        real = fp.forward(w,tuple(x))
        target = max(x)
        delta = real[target]-max(v for j,v in enumerate(real) if j != target)
        reference = e.as_float(real)
        raw.update(reference)
        for variant in variants:
            rejected = np.zeros(p+64,np.uint64)
            near = np.zeros_like(rejected)
            _, outputs = e.run_block(lib,front,rejected,near,q,q+1,p,64,variant,True)
            observed = outputs[prefix-p]
            require(np.array_equal(reference,observed),f"logit disagreement {x}")
            flag = 1<<q
            require(bool(int(rejected[prefix])&flag)==(delta<=0),"wrong strict bit")
            require(bool(int(near[prefix])&flag)==(0<delta*100<=fp.ONE),"wrong margin bit")
    return dict(cases=len(cases),logits=len(cases)*64,variants=list(variants),digest=raw.hexdigest())


def exps(lib):
    grid = -np.arange(9601,dtype=np.float32)/np.float32(64)
    small = -np.array([2.0**x for x in range(-149,7)],np.float32)
    special = np.asarray([-0.,-150.,-149.,-2**-25,-2**-24,-104.,-103.,-87.,-86.,
                          -np.finfo(np.float32).max],np.float32)
    args = np.concatenate([special,grid,small])
    with np.errstate(under="ignore",over="ignore"):
        args = np.concatenate([args,np.nextafter(args,np.float32(-np.inf)),
                               np.nextafter(args,np.float32(0.))])
    args = np.unique(args[np.isfinite(args) & (args<=0)])
    direct, fast = np.empty_like(args),np.empty_like(args)
    for out, flag in [(fast,0),(direct,1)]:
        require(lib.exp_test(len(args),args,out,flag)==0,"exponent status")
    require(np.array_equal(direct,fast),"MPFR vs bounded evaluation")
    positions = np.unique(np.r_[np.arange(0,len(args),83),np.flatnonzero(args>=-2**-24)])
    for i in positions:
        exact = fp.exp_neg(int(float(args[i])*fp.ONE))
        require(int(float(fast[i])*fp.ONE)==exact,"exp integer comparison")
    for x in (np.nan, np.inf, -np.inf, 1.0):
        arg = np.array([x],np.float32)
        require(lib.exp_test(1,arg,fast,0)!=0,"invalid exp input")
    return dict(boundary_values=len(args),integer_values=len(positions),invalid_rejected=4,
                exponent_digest=sha256(fast).hexdigest())


def measure(lib,shape):
    w,digest = weights(shape,50)
    front = e.prepare(lib,w)
    k = front.k
    v = range(4)
    n = 1<<18
    exposures = [[] for _ in v]
    runs = []
    for j in range(8):
        q = 8*j
        reference = None
        start = 0 if k==4 else ((j*2704157) % (64**4-n)) & -64
        for variant in [(h+j)%4 for h in v]:
            bad = np.zeros(start+n,np.uint64)
            begin = perf_counter()
            ties,_ = e.run_block(lib,front,bad,None,q,q+4,start,n,variant)
            elapsed = perf_counter()-begin
            exposed = bad[start:].copy()
            if reference is not None:
                require(ties==reference[0] and np.array_equal(exposed,reference[1]),"kernel mismatch")
            reference = ties, exposed
            exposures[variant].append(elapsed)
            runs.append([q,start,variant,elapsed])
            del bad
    print(shape, list(map(statistics.median,exposures)),flush=True)
    count = verify_front(w,front)
    t = perf_counter()
    all_mpfr = e.prepare(lib,w,True)
    require(np.array_equal(front.arrays[3],all_mpfr.arrays[3]),"MPFR disagrees with exponential table")
    reference_s = perf_counter()-t
    cases = list(product(range(2),repeat=k)) + [tuple([63]*k), (63,)+tuple([0]*(k-1))]
    cases += [tuple(((i+5)*j+j*j+i*11)%64 for j in range(k)) for i in range(12)]
    audit = probes(lib,w,front,v,cases)
    return dict(shape=shape,seed=50,weight=digest,runs=runs,median=list(map(statistics.median,exposures)),
                input_count_per_run=4*n,front_end_values=count,exponent_valid=front.n_exp,
                exponent_fallback=front.fallback,reference_s=reference_s,probes=audit)


def run():
    with e.build() as lib:
        assembly = subprocess.check_output([shutil.which("objdump"),"-d",lib._name],text=True)
        fma = [line for line in assembly.splitlines() if any(x in line for x in ("vfmadd","vfmsub","vfnmadd","vfnmsub"))]
        require(not fma,"FMA in binary")
        audit = exps(lib)
        rows = [measure(lib,s) for s in ("4-64","5-64")]
        scores = [sum(r["median"][i] for r in rows) for i in range(4)]
        variant = min(range(4),key=scores.__getitem__)
        return dict(build=lib.build_info,version=e.digest(__file__),fallback_tests=audit,
                    rows=rows,sums=scores,preferred=variant,assembly_fma_count=len(fma))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    report = run()
    print("preferred",report["preferred"],report["sums"])
    if args.out: write(args.out,report)
