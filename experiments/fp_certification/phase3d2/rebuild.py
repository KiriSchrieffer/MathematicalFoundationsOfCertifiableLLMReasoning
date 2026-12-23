"""Build the F4 residual forest directly from a 4-64 model. No archived decisions.

The untrusted Cubic proposal labels disjoint input subsets only. All branches,
including the proposed interior, must pass the directed integer F4 checker.
"""
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
from math import comb, prod
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from experiments.gross_reproduction.proofs import cubic
from ..phase3c import arithmetic as fp
from ..phase3c.checker import require, validate
from ..phase3d import engine
from ..phase3d.coeff import coefficients
from ..phase3d.tables import BITS, N, NAMES, Q
from .forest import _roots, _children, boxes


def _payload(x):
    """Pack validated binary32 grid units without a host arithmetic conversion."""
    a = abs(x)
    shift = max(0, a.bit_length()-24)
    return (int(x < 0) << 31) | ((a >> shift) + (shift << 23))


def _mask(w):
    arrays = {name: np.array([[_payload(x) for x in row] for row in mat],
                             dtype="<u4").view("<f4") for name, mat in w.items()}
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        return cubic.construct(arrays)


def _partition(mask):
    """Return inside groups and disjoint (low maximum, occupancy) outside groups."""
    require(isinstance(mask,np.ndarray) and mask.dtype == np.bool_ and
            mask.shape == (64,64,4,64), "invalid Cubic mask shape")
    selected = {}
    for q,m,n in np.argwhere(mask.any(-1)).tolist():
        opts = np.flatnonzero(mask[q,m,n]).tolist()
        require(q<=m and n<=3-(q<m) and (opts[-1]<m if n else opts==[m]),
                "invalid Cubic membership")
        selected[q,m,n] = opts if n else []
    inside = [(*key,S,0,-1,-1) for key,S in sorted(selected.items())]
    outside = []
    for q in range(64):
        for m in range(q,64):
            if (q,m,0) not in selected:
                outside.append((q,m,0,[],0,-1,0))
            for n in range(1,4-(q<m)):
                S = selected.get((q,m,n),[])
                accepted = set(S)
                mass = comb(3,n)*len(S)**n
                for cut in range(m):
                    # Achieve cut once or more. Exclude all-inside prefixes.
                    sub = (cut+1)**n - cut**n
                    if cut in accepted:
                        smaller = sum(t < cut for t in S)
                        sub -= (smaller+1)**n - smaller**n
                    if sub:
                        for pattern in range(8):
                            if pattern.bit_count()==n:
                                outside.append((q,m,n,S,1,cut,pattern))
                                mass += sub
                require(mass == comb(3,n)*m**n, "parent coverage")
    return inside, outside


@contextmanager
def _compiled():
    compiler = shutil.which(os.environ.get("CXX","g++"))
    if not compiler:
        raise RuntimeError("g++ with __int128 is required")
    win = os.name == "nt"
    flags = engine.FLAGS + (["-static"] if win else ["-fPIC"])
    with tempfile.TemporaryDirectory() as directory:
        dll = Path(directory)/("windows.dll" if win else "windows.so")
        subprocess.run([compiler,*flags,str(Path(__file__).with_name("windows.cpp")),
                        "-o",str(dll)],check=True)
        lib = ct.CDLL(str(dll))
        matrix = np.ctypeslib.ndpointer(dtype=np.int64,ndim=2,flags="C_CONTIGUOUS")
        marks = np.ctypeslib.ndpointer(dtype=np.uint8,ndim=3,flags="C_CONTIGUOUS")
        lib.f4_windows.argtypes = [ct.POINTER(ct.c_void_p),matrix,ct.c_int,matrix,
                                   ct.c_int,ct.c_int,marks,matrix]
        lib.f4_windows.restype = ct.c_int
        try:
            yield lib
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


class _Evaluator:
    def __init__(self, lib, coeff, groups):
        self.lib = lib
        self.groups, self.expected = engine.packed(groups)
        self.scores = []
        self.unique = []
        rank = np.empty((64,N),dtype=np.int64)
        for q,table in enumerate(coeff["scores"]):
            scores = [v for row in table[:-1] for v in row]+[table[-1][q]]
            unique = sorted(set(scores))
            ranks = {v:i for i,v in enumerate(unique)}
            rank[q] = [ranks[v] for v in scores]
            self.scores.append(scores)
            self.unique.append(unique)
        self.ready = np.zeros((64,N,N),dtype=np.uint8)
        self.bounds = np.zeros((64,N,N,4),dtype=np.int64)
        ends = [[((2**24-1)**d*Q) >> (24*d), -((-(2**24+1)**d*Q) >> (24*d))]
                for d in (3,3,2,1)]
        ends.append([0,-((-2**72*Q)//(2**24-1)**3)])
        data = dict(coeff,rank=rank,bounds=self.bounds,delta=np.asarray(ends,dtype=np.int64),
                    real=np.zeros((64,4,64,64),dtype=np.int64))
        self.tables = [data[name] for name in NAMES]
        require(BITS==44 and N==193 and [t.shape for t in self.tables]==engine.SHAPES and
                all(t.dtype==np.int64 and t.flags.c_contiguous for t in self.tables),
                "unexpected F4 table layout")
        for name in ("a","b"):
            require(-128*Q<=data[name].min() and data[name].max()<128*Q,"signal range")
        for name in ("C","E"):
            require(0<=data[name].min() and data[name].max()<=Q,"loss range")
        self.ptrs = (ct.c_void_p*len(self.tables))(*(t.ctypes.data for t in self.tables))

    def run(self, windows, discover=False):
        windows = np.ascontiguousarray(windows,dtype=np.int64)
        require(windows.shape==(len(windows),7) and len(windows)<2**31,
                "invalid window layout")
        result = np.empty((len(windows),3),dtype=np.int64)
        code = self.lib.f4_windows(self.ptrs,self.groups,len(self.groups),windows,
                                   len(windows),int(discover),self.ready,result)
        require(code==0 and np.all((result[:,0]>0)==(result[:,1]>0)), "F4 branch failure")
        return result

    def initial(self):
        full = np.empty((len(self.groups),7),dtype=np.int64)
        full[:,0] = np.arange(len(full))
        full[:,1:4], full[:,4:7] = 0,63
        meta = self.run(full,discover=True)
        require(np.array_equal(meta[:,0],self.expected) and int(meta[:,0].sum())==64**4,
                "incomplete parent partition")
        # Every descendant restricts one of these parent domains. Every
        # reachable slot/pivot pair in a descendant was live in its parent.
        for q in range(64):
            for pivot,t in np.argwhere(self.ready[q]).tolist():
                x = fp.rn(self.scores[q][t]-self.unique[q][pivot])
                h = fp.exp_neg(x)
                require(0<=h<=fp.ONE, "invalid exponential")
                self.bounds[q,pivot,t,:2] = [h>>(149-BITS), -((-h)>>(149-BITS))]
                self.ready[q,pivot,t] = 2
        result = self.run(full)
        require(np.array_equal(result[:,:2],meta[:,:2]), "changed parent census")
        return result


def _residual(evaluator, inside, outside, initial):
    cut = len(inside)
    interior, refined = initial[:cut], initial[cut:]
    # Keep the original low-set description for interior failures. The caller
    # expands the possible occupancies instead of silently dropping these cells.
    roots = [(g,[],[],size,-1,value) for g,(size,_,value) in
             zip(inside,interior.tolist(),strict=True) if value<=0]
    unresolved_inside = sum(node[3] for node in roots)
    todo = [(i,lo,hi) for i,lo,hi,_ in _roots(outside,refined[:,2].tolist())]
    pending = int(refined[refined[:,2]<=0,0].sum())
    certified = int(initial[initial[:,2]>0,0].sum())
    levels = []
    for depth in range(5):
        if not todo:
            break
        windows = [[i+cut,*lo,*hi] for i,lo,hi in todo]
        result = evaluator.run(windows)
        require(int(result[:,0].sum())==pending, "window population mismatch")
        levels.append(dict(depth=depth, windows=len(todo), branches=int(result[:,1].sum()),
                           inspected=pending, accepted=int(result[result[:,2]>0,0].sum())))
        following = []
        pending = 0
        for (i,lo,hi),(count,_,value) in zip(todo,result.tolist(),strict=True):
            size = sum(prod(map(len,b)) for b in boxes(outside[i],lo,hi))
            require(size==count,"window shape mismatch")
            if not count:
                continue
            if value>0:
                certified += count
            elif count>4 and depth<4:
                following.extend((idx,a,b) for idx,a,b,_ in _children(i,lo,hi,False))
                pending += count
            else:
                roots.append((outside[i],lo,hi,count,depth,value))
        todo = following
    mass = sum(row[3] for row in roots)
    require(not todo and pending==0 and certified+mass==64**4, "unaccounted input")
    stats = dict(inside_groups=cut,refine_groups=len(outside),
                 initial_branches=int(initial[:,1].sum()),inside_unresolved=unresolved_inside,
                 levels=levels,certified=certified,remaining=mass,root_count=len(roots))
    return roots, stats


def fresh(w):
    """Return (residual roots, 44-bit coefficient dictionary, run statistics).

    Only raw grid weights are required. Never consult prior decisions or F0.
    """
    start = perf_counter()
    require(validate(w)==(4,64,32),"expected 4-64-32")
    mask = _mask(w)
    inside,outside = _partition(mask)
    t1 = perf_counter()
    coeff = coefficients(w,BITS)
    t2 = perf_counter()
    with _compiled() as lib:
        t3 = perf_counter()
        evaluator = _Evaluator(lib,coeff,inside+outside)
        initial = evaluator.initial()
        t4 = perf_counter()
        roots,stats = _residual(evaluator,inside,outside,initial)
        stats.update(exp_pairs=int(np.count_nonzero(evaluator.ready)),
                     mask_sha256=sha256(mask.tobytes()).hexdigest(),
                     initial_sha256=sha256(initial.tobytes()).hexdigest())
    stats.update(layout_s=t1-start,coeff_s=t2-t1,compile_s=t3-t2,initial_s=t4-t3,
                 windows_s=perf_counter()-t4,total_s=perf_counter()-start)
    return roots,coeff,stats
