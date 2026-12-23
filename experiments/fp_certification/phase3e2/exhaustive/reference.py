"""Second full census on 5-64 archived models, using direct MPFR and 3C kernels.

The primary failure file and its counts are opened only after writing the
new records. No supplied prediction, rank or membership controls the scan.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
from time import perf_counter,process_time

import numpy as np
import psutil

from ...phase3c.checker import OLD as WEIGHTS, require, decode, GRAPH
from ...phase3c import arithmetic as fp
from .calibration import write
from .run import OUT as PRIMARY, raw, persist, SCALE, CONFIG
from .summary import load_failed

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"/"reference_v1"
BASE="fb66d6839269984c89a59cc6b505eb82a21e2a64c6ec1e5661fb2002ee6bf49e"
ORIGINAL="e0171253e171aecd620bfc7b2b6756250ed388b2f3d4f3db7e2773639b7a1bb7"
P=64**4
DOMAIN=64**5


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def attach(path,signature):
    require(digest(path)==signature, "compiler output changed")
    lib=ct.CDLL(str(path))
    f32=np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u8=np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.version.restype=ct.c_char_p
    lib.pre5.argtypes=[f32]*9
    lib.exponents.argtypes=[ct.c_int,f32,f32]
    lib.direct5.argtypes=[ct.c_int]+[f32]*6+[u8]
    for word in ("pre5","exponents","direct5"):
        getattr(lib,word).restype=ct.c_int
    return lib


def roster():
    original=HERE/"../../phase3c/exhaustive.cpp"
    require(digest(original)==ORIGINAL,"3C source moved")
    fixed=json.loads(raw(SCALE/"design.json",CONFIG))
    jobs=[]
    for name,seed,recorded in fixed["ordered"]:
        if name=="5-64":
            folder=SCALE/name/str(seed)
            status=json.loads((folder/"status.json").read_bytes())
            require(status["status"]=="passed","seal unavailable")
            info=json.loads(raw(folder/"audit.json",status["audit"]))
            header=json.loads(raw(folder/"seal.json",info["digests"]["seal.json"]))["header"]
            require(header["shape"]==[5,64,32] and header["source"]==recorded,"wrong seal")
            jobs.append(dict(seed=seed,archive=recorded,weights=header["weights"]))
    require(len(jobs)==10,"unplanned job")
    programs={p:digest(HERE/p) for p in ("reference.cpp","reference.py","../../phase3c/arithmetic.py",
              "../../phase3c/checker.py","run.py","summary.py","calibration.py")}
    return dict(graph=GRAPH,scale=CONFIG,oracle=ORIGINAL,primary=BASE,jobs=jobs,sources=programs)


@contextmanager
def compile_lib():
    tic=perf_counter()
    compiler=shutil.which(os.environ.get("CXX","g++"))
    flags=["-std=c++17","-O3","-mavx2","-mno-fma","-fno-fast-math","-ffp-contract=off",
           "-mfpmath=sse","-shared","-static" if os.name=="nt" else "-fPIC"]
    with tempfile.TemporaryDirectory() as tmp:
        output=Path(tmp)/("reference.dll" if os.name=="nt" else "reference.so")
        subprocess.run([compiler,*flags,str(HERE/"reference.cpp"),"-o",str(output),
                        "-lmpfr","-lgmp"],check=True)
        code=subprocess.check_output([shutil.which("objdump"),"-d",str(output)],text=True)
        require(not any(tag in code for tag in ("vfmadd","vfmsub","vfnmadd","vfnmsub")),"unexpected FMA")
        sign=digest(output)
        yield output,dict(seconds=perf_counter()-tic,flags=flags,binary=sign,fma=False,
                          compiler=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0])


def init(path,signature):
    global LIB
    LIB=attach(path,signature)
    if os.name=="nt": psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def weights(task):
    data=raw(WEIGHTS/"models"/("5-64-%d.npz"%task["seed"]),task["archive"])
    with np.load(BytesIO(data),allow_pickle=False) as archive:
        require(set(archive.files)==set("EPQKVOU"),"tensor inventory")
        values={name:np.ascontiguousarray(archive[name]) for name in archive.files}
    for k,t in values.items():
        require(t.dtype.str=="<f4" and t.shape==({"P":5,"E":64}.get(k,32),64 if k=="U" else 32)
                and np.isfinite(t).all(),"tensor format")
    integers={k:[[decode(bits) for bits in row] for row in t.view("<u4").tolist()]
              for k,t in values.items()}
    require(sha256(json.dumps(integers,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()
            ==task["weights"],"normalization")
    return values,integers


def compute(task):
    seed=task["seed"]
    folder=OUT/str(seed)
    folder.mkdir(exist_ok=False)
    tic=perf_counter()
    w,integer=weights(task)
    r=np.empty((64,32),np.float32)
    scores=np.empty((64,5,64),np.float32)
    vals=np.empty((5,64,32),np.float32)
    shifts=np.empty((64,257,257),np.float32)
    require(LIB.pre5(*(w[k] for k in "EPQKV"),r,scores,vals,shifts)==0,"reference front")
    lut=np.empty_like(shifts)
    require(LIB.exponents(shifts.size,shifts,lut)==0,"MPFR outside bracket")
    require(np.array_equal(lut<0,shifts>0),"bad positive sentinel")
    del shifts
    ready=perf_counter()
    cpu=process_time()
    status=np.empty(P,np.uint8)
    counts=np.zeros(8,np.int64)
    failed=[]
    ties=[]
    scan_s=0.0
    for q in range(64):
        start=perf_counter()
        require(LIB.direct5(q,r,scores,vals,lut,w["O"],w["U"],status)==0,"reference graph")
        scan_s+=perf_counter()-start
        counts+=np.bincount(status,minlength=8)
        a=np.flatnonzero(status).astype(np.uint32)
        b=np.flatnonzero(status&2).astype(np.uint32)
        failed.append(a*64+q)
        ties.append(b*64+q)
    ids=np.sort(np.concatenate(failed))
    eq=np.sort(np.concatenate(ties))
    scan_cpu=process_time()-cpu
    done=perf_counter()
    require(len(ids)+counts[0]==counts.sum()==DOMAIN and counts[4]==counts[5]==counts[2]==0,
            "bad tie code")
    require(np.all(ids[1:]>ids[:-1]) and int(counts[3]+counts[6]+counts[7])==len(eq),"rank error")
    tie_rows=[]
    for value in eq.tolist():
        x=[(value>>(6*j))&63 for j in range(4,-1,-1)]
        y=fp.forward(integer,x)
        top=max(y)
        winners=[j for j,z in enumerate(y) if z==top]
        require(len(winners)>=2,"false tie")
        tie_rows.append(dict(id=value,x=x,maximum=max(x),winners=winners,
                             target_on_top=max(x) in winners))
    target_ties=sum(item["target_on_top"] for item in tie_rows)
    require(int(counts[6]+counts[7])==target_ties,"tie classification")
    saved=persist(folder/"failed.npy.gz",ids)
    evidence=dict(seed=seed,weights=task["weights"],domain=DOMAIN,mpfr=LIB.version().decode(),
                  preparation_s=ready-tic,execution_s=done-ready,scan_only_s=scan_s,
                  execution_cpu_s=scan_cpu,failed=len(ids),strict=int(counts[0]),
                  counts=counts.tolist(),target_ties=target_ties,top_ties=len(eq),ties=tie_rows,
                  archive=saved,seal_s=perf_counter()-tic)
    write(folder/"sealed.json",evidence)
    # No primary output opened before persisting this independent result.
    previous=json.loads(raw(PRIMARY/"complete.json",BASE))
    ref=next(item for item in previous["results"] if item["cohort"]=="five" and item["seed"]==seed)
    primary=json.loads(raw(PRIMARY/"five"/str(seed)/"checked.json",ref["checked"]))
    require(primary["weight"]==task["weights"] and primary["target_ties"]==target_ties and
            primary["strict"]==int(counts[0]) and primary["failed_archive"]["raw"]==saved["raw"]
            and np.array_equal(ids,load_failed("five",seed)),"primary disagreement")
    memory=psutil.Process().memory_info()
    report=dict(seed=seed,primary=ref["checked"],sealed=digest(folder/"sealed.json"),
                domain=DOMAIN,exact_ids=True,failed=len(ids),target_ties=target_ties,
                top_ties=len(eq),elapsed=perf_counter()-tic,scan_s=scan_s,
                peak_bytes=int(getattr(memory,"peak_wset",memory.rss)))
    require(report["peak_bytes"]<4*2**30,"worker memory")
    write(folder/"agreement.json",report)
    print(seed,"direct MPFR",round(scan_s,2),len(ids),len(eq),target_ties,flush=True)
    return report


def run(workers):
    require(1<=workers<=5 and psutil.virtual_memory().available>3*2**30,"worker limits")
    design=roster()
    OUT.mkdir(exist_ok=False)
    write(OUT/"plan.json",design)
    ti=perf_counter()
    with compile_lib() as (lib,meta):
        write(OUT/"build.json",meta)
        with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(str(lib),meta["binary"])) as pool:
            results=list(pool.map(compute,design["jobs"],chunksize=1))
    require(design==roster(),"source changed")
    write(OUT/"complete.json",dict(plan=digest(OUT/"plan.json"),build=digest(OUT/"build.json"),
          workers=workers,wall_s=perf_counter()-ti,results=results,
          totals={k:sum(r[k] for r in results) for k in ("domain","failed","target_ties","top_ties","scan_s")}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=5)
    run(p.parse_args().workers)
