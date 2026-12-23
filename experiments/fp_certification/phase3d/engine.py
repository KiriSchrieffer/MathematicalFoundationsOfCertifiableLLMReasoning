"""Phase 3D compiled fixed-point inner loops, specialized to the three 4-64 models."""
from contextlib import contextmanager
import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import os
import tempfile
import numpy as np

from ..phase3c.checker import require
from .layout import cardinality
from .tables import BITS

HERE = Path(__file__).resolve().parent
FLAGS = ["-std=c++17","-O3","-Wall","-Wextra","-fno-fast-math","-ffp-contract=off","-shared"]
SHAPES = [(64,193),(64,193,193,4),(64,4,64,64),(64,64,64),(64,4,64,64),
          (64,64,64),(64,4,64,64),(64,64),(4,64,64),(64,64),(4,64,64),(5,2)]


@contextmanager
def compiled():
    cc = shutil.which(os.environ.get("CXX", "g++"))
    if not cc:
        raise RuntimeError("g++ required")
    with tempfile.TemporaryDirectory() as folder:
        win = os.name == "nt"
        target = Path(folder) / ("dp.dll" if win else "dp.so")
        options = FLAGS + (["-static"] if win else ["-fPIC"])
        subprocess.run([cc, *options, str(HERE/"compare.cpp"), "-o", str(target)],check=True)
        lib = ct.CDLL(str(target))
        array = np.ctypeslib.ndpointer(dtype=np.int64, ndim=2, flags="C_CONTIGUOUS")
        lib.measure.argtypes = [ct.POINTER(ct.c_void_p),array,ct.c_int,ct.c_int,array]
        lib.measure.restype = ct.c_int
        compiler = subprocess.check_output([cc,"--version"],text=True).splitlines()[0]
        try:
            yield lib,dict(compiler=compiler,flags=options)
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def packed(rows):
    out = []
    for q,m,n,S,mode,cut,pattern in rows:
        require(0<=q<=m<64 and 0<=n<=3-(q<m) and mode in (0,1), "q,m,n,mode")
        require(S == sorted(set(S)) and all(type(t) is int and 0<=t<m for t in S), "illegal low")
        require(-1<=cut<m and (pattern==-1 or (0<=pattern<8 and pattern.bit_count()==n)),
                "cut or fixed occupancy")
        out.append((q,m,n,sum(1<<t for t in S),mode,cut,pattern))
    return np.asarray(out,dtype=np.int64),np.asarray([cardinality(g) for g in rows], dtype=np.int64)


def measure(lib, data, pack, method):
    groups, expected = pack
    require(BITS==44 and 1<=method<=4 and groups.shape==(len(expected),7), "wrong configuration")
    require([t.shape for t in data]==SHAPES and all(t.dtype==np.int64 and t.flags.c_contiguous for t in data),
            "invalid table layout")
    ptrs = (ct.c_void_p*len(data))(*(t.ctypes.data for t in data))
    out = np.empty((len(groups),66),np.int64)
    status = lib.measure(ptrs,groups,len(groups),method,out)
    require(status==0 and np.array_equal(expected,out[:,0]) and np.all(out[:,1]>0), "incomplete branch census")
    return out


def minima(out,pack):
    # Ignore the target column. The submitted weighted floor uses 40 fractional bits.
    bounds = out[:,2:].copy()
    bounds[np.arange(len(bounds)),pack[0][:,1]] = np.iinfo(np.int64).max
    return bounds.min(axis=1) >> (BITS-40)
