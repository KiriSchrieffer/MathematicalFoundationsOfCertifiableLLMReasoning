"""Single-thread all-input F0 for sealed Gross weights. No label input."""

from contextlib import contextmanager
import ctypes as ct
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from ...phase3c.checker import ONE, GRAPH, require, validate

HERE = Path(__file__).resolve().parent
SRC = HERE/"strict.cpp"
FLAGS = ["-std=c++17","-O3","-mavx2","-mpopcnt","-mno-fma","-mtune=native",
         "-fno-fast-math","-ffp-contract=off","-mfpmath=sse","-shared",
         "-static" if os.name=="nt" else "-fPIC"]
VARIANT = 3


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def bind(path, meta):
    lib = ct.CDLL(str(path))
    f,u,s = [np.ctypeslib.ndpointer(dtype=t,flags="C_CONTIGUOUS") for t in (np.float32,np.uint64,np.uint32)]
    i = ct.c_int
    lib.version.restype = ct.c_char_p
    lib.prepare.argtypes = [i]+[f]*8
    lib.lookup.argtypes = [i,f,f,u,i]
    lib.exp_test.argtypes = [i,f,f,i]
    lib.full_scan.argtypes = [i]*7+[f]*6+[u]*3+[ct.c_void_p]
    lib.population.argtypes = [u,i]
    lib.unpack_ids.argtypes = [u,i,s,ct.c_uint64]
    lib.population.restype = lib.unpack_ids.restype = ct.c_uint64
    for name in ("prepare","lookup","exp_test","full_scan"):
        getattr(lib,name).restype = ct.c_int
    lib.build_info = dict(meta, mpfr=lib.version().decode())
    return lib


def close(lib):
    if os.name == "nt":
        import _ctypes
        _ctypes.FreeLibrary(lib._handle)


@contextmanager
def build():
    tic = perf_counter()
    cpu = np.core._multiarray_umath.__cpu_features__
    require(cpu.get("AVX2") and cpu.get("POPCNT"),"need AVX2 and POPCNT")
    cc = shutil.which(os.environ.get("CXX","g++"))
    if cc is None:
        raise RuntimeError("g++ with MPFR and GMP required")
    src = digest(SRC)
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/("strict.dll" if os.name=="nt" else "strict.so")
        subprocess.run([cc,*FLAGS,str(SRC),"-o",str(binary),"-lmpfr","-lgmp"],check=True)
        require(digest(SRC)==src,"source changed at compile time")
        info = dict(flags=FLAGS, source=src, source_sha256=src, binary=digest(binary),
                    driver=digest(Path(__file__)),
                    compiler=subprocess.check_output([cc,"--version"],text=True).splitlines()[0])
        lib = bind(binary,info)
        lib.build_info["seconds"] = perf_counter()-tic
        try:
            yield lib
        finally:
            close(lib)


def as_float(matrix):
    # Pack validated integer-lattice values as payloads. This also preserves
    # subnormal inputs if the caller has enabled DAZ or FTZ in its own frame.
    def payload(x):
        a = abs(x)
        shift = max(a.bit_length()-24,0)
        return ((x<0)<<31) | ((shift<<23)+(a>>shift))
    data = np.asarray(matrix,dtype=object)
    raw = np.fromiter((payload(x) for x in data.flat),np.uint32,count=data.size)
    return raw.view(np.float32).reshape(data.shape)


@dataclass
class Front:
    k: int
    arrays: tuple
    timing: dict
    n_exp: int
    fallback: int


def prepare(lib,w,reference=False):
    tic = perf_counter()
    k,v,d = validate(w)
    require((k,v,d) in ((4,64,32),(5,64,32)),"only K4/K5 V64 d32")
    raw = {n:as_float(mat) for n,mat in w.items()}
    first = perf_counter()
    res = np.empty((v,d),np.float32)
    scores = np.empty((v,k,v),np.float32)
    val = np.empty((k,v,d),np.float32)
    status = lib.prepare(k,*(raw[t] for t in "EPQKV"),res,scores,val)
    require(status==0, f"front arithmetic rejected {status}")
    second = perf_counter()
    m = 1 + (k-1)*v
    lut = np.empty((v,m,m),np.float32)
    counts = np.zeros(2,np.uint64)
    status = lib.lookup(k,scores,lut,counts,int(reference))
    require(status==0, f"exponent arithmetic rejected {status}")
    third = perf_counter()
    return Front(k,(res,scores,val,lut,raw["O"],raw["U"]),
                 dict(validate_pack=first-tic,front=second-first,exponent=third-second),
                 int(counts[0]),int(counts[1]))


def run_block(lib,front,bad,near,q0=0,q1=64,first=0,count=None,variant=VARIANT,probe=False):
    n = 64**(front.k-1)
    count = n-first if count is None else count
    require(0<=first<first+count<=n and first%64==0 and count%64==0 and
            0<=q0<q1<=64 and (not probe or q1-q0==1),"scan window")
    require(type(variant) is int and 0<=variant<=3,"unknown kernel variant")
    require(bad.ndim==1 and len(bad)>=first+count and bad.flags.writeable,"failure buffer")
    require(near is None or (near.ndim==1 and len(near)>=first+count and near.flags.writeable),"margin buffer")
    ties = np.zeros(1,np.uint64)
    out = np.empty((count,64),np.float32) if probe else None
    status = lib.full_scan(front.k,variant,int(near is not None),q0,q1,first,count,
                           *front.arrays,bad,bad if near is None else near,ties,
                           out.ctypes.data if probe else None)
    require(status==0, f"nonfinite or invalid scan {status}")
    return int(ties[0]),out


def unpack(lib, masks):
    n = int(lib.population(masks,len(masks)))
    require(n<=400_000_000,"dense output: keep streaming masks rather than allocating IDs")
    ids = np.empty(n,dtype=np.uint32)
    got = lib.unpack_ids(masks,len(masks),ids,n)
    require(got==n,"ID count mismatch")
    return ids


def scan(lib,w,strict_only=True,*,variant=VARIANT):
    """Return ascending uint32 C-order IDs of non-strict inputs.

    Timings include model validation, packing, all lookups, the ordered graph,
    and compact ID extraction. The caller times disk I/O and compilation.
    """
    require(type(strict_only) is bool, "strict_only flag")
    tic = perf_counter()
    front = prepare(lib,w)
    domain = 64**front.k
    bad = np.zeros(domain//64,np.uint64)
    near = None if strict_only else np.zeros_like(bad)
    first = perf_counter()
    ties,_ = run_block(lib,front,bad,near,variant=variant)
    second = perf_counter()
    failed = unpack(lib,bad)
    low = None if strict_only else unpack(lib,near)
    result = dict(domain=domain,failed=failed,low=low,strict=domain-len(failed),target_ties=ties,
                  strict_wrong=len(failed)-ties,variant=variant,graph=GRAPH,strict_only=strict_only,
                  exponent_slots=front.n_exp,mpfr_fallbacks=front.fallback)
    stop = perf_counter()
    result.update(timing=dict(**front.timing,prepare=first-tic,scan=second-first,compact=stop-second),
                  elapsed_s=stop-tic)
    return result
