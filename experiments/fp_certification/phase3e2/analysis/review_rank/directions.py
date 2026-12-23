"""Fresh reconstruction of the frozen S1 tables and DP verification of ordered cells.

The native dynamic checker pre-dates confirm_v1. This script only calls its
verification entry point. It never calls the order proposer or training driver.
"""
import sys
from contextlib import contextmanager
import argparse
import gc
import shutil
import subprocess
import tempfile
from source import *
from layout import stream
import numpy as np
import ctypes as ct

ROOT=HERE.parents[1]
SOURCES={
    "scale/engine.py":"b2843626a2230d6310d6f7551f973383ec031a2201533905c40b3bc49357ded8",
    "scale/scale.cpp":"16fb773ae49a08f5fae219240dbf0c6e1625b000692e7246ac16bf9499e9c6f4",
    "verification/scale.cpp":"886042dfcb7d6e0733fac35ef0fdfa7d2e0da48837ccf432de39071a2b67f79e",
    "verification/choice.cpp":"8e8775dce9c086a8d21296ffa5050f933f55301a028cc71e5707ce9bc5b4ee0a",
    "native.cpp":"9a92eedb5c64ff083cc57b893c2f77950ece0c2f3ef9673ea31e8a47eb8e2a17",
    "accelerated.py":"1ca38b31df56d6987ec0e6e5cb5afbc4f04e38194a552e058701857210c17989"}


def check_sources():
    for name,sig in SOURCES.items():read(ROOT/name,sig)


@contextmanager
def kernel(engine):
    cc=shutil.which(os.environ.get("CXX","g++"))
    require(cc is not None,"C++ toolchain missing")
    win=os.name=="nt"
    args=["-std=c++17","-O3","-Wall","-Wextra","-fno-fast-math","-ffp-contract=off","-shared",
          "-static" if win else "-fPIC"]
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        dst=Path(folder)/("ordered.dll" if win else "ordered.so")
        subprocess.run([cc,*args,str(ROOT/"scale"/"scale.cpp"),str(ROOT/"verification"/"choice.cpp"),
                        "-lgmp","-o",str(dst)],check=True)
        lib=ct.CDLL(str(dst))
        ar,ut,sh=map(engine.ac._arr,(np.int64,np.uint64,np.int16))
        i=ct.c_int
        lib.project_dim.argtypes=[i]*3+[ar,ar,ut,ut]+[i]*4+[ct.POINTER(ct.c_char_p)]+[ar]*4
        lib.weight_row.argtypes=[i]*4+[ar,ut,ar]
        lib.replay_choices.argtypes=[i,i,i,ct.POINTER(ct.c_void_p),ar,sh]
        for function in (lib.project_dim,lib.weight_row,lib.replay_choices):function.restype=i
        lib.grid=engine.ac.grid()
        try:yield lib
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def verify(job,lib,engine):
    e=Evidence(job)
    t=engine.prepare(lib,e.w)
    require((t.k,t.v,t.d)==(e.k,e.v,32),"table dimensions")
    tables=sha256()
    tables.update(t.scores)
    for arr in t.parts:tables.update(arr)
    ok=0
    for q,row in stream(e):
        z=engine.enclosure(lib,t,q)
        tables.update(z)
        code=lib.replay_choices(e.k,e.v,q,t.ptrs,z,row)
        require(code==0,(name(job),q,"dynamic DP",code))
        ok+=1
    require(ok==e.v,"incomplete root table")
    return dict(model=name(job),weight=e.identity,seal=job["audit"],rows=ok,table=tables.hexdigest(),
                data=e.order["content"],sources=digest(wire(SOURCES)),verified=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cpu",type=int,required=True)
    ap.add_argument("--parts",type=int,default=1)
    ap.add_argument("--shard",type=int,default=0)
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    check_cpu(args.cpu)
    check_sources()
    sys.path.insert(0,str(HERE.parents[4]))
    from experiments.fp_certification.phase3e2.scale import engine
    require(Path(engine.__file__).resolve()==ROOT/"scale"/"engine.py","wrong table implementation")
    ordered=sorted(jobs(),key=lambda r:(-int(r["entry"]["shape"].split("-")[1]),
                                        -int(r["entry"]["shape"].split("-")[0]),r["entry"]["seed"]))
    complete=0
    with kernel(engine) as lib:
        for i,j in enumerate(ordered):
            if i%args.parts!=args.shard:continue
            tag=name(j)
            path=HERE/"directions"/(tag+".json")
            if args.resume and path.exists():continue
            check_cpu(args.cpu)
            try:output(path,wire(verify(j,lib,engine)))
            except Exception as exc:
                report_failure("directions",tag,exc)
                raise
            gc.collect()
            complete+=1
            if complete<8 or not complete%8:print(tag,complete,flush=True)
    check_sources()


if __name__=="__main__":main()
