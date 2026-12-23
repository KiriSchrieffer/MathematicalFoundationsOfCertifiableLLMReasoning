"""Independent ABI and bit-exact audit of fast/interval.cpp only.

Compiles the given external source in private temporary storage. No solver,
F0, reference choice or archived candidate label is passed to the native side.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from collections import Counter
from itertools import product

import numpy as np
from ...phase3c import arithmetic as fp,checker,small
from . import terminal,terminal_audit,terminal_near,test_terminal

I=fp.ONE
HERE=Path(__file__).resolve().parent
KERNEL=HERE.parent/"fast"/"interval.cpp"
require=checker.require


def encode(a):
    """Exact binary32 bits, no rounded cast of a nonrepresentable value."""
    n=abs(a)
    power=max(0,n.bit_length()-24)
    tail=n>>power
    require(n==tail<<power and n<=fp.MAX,"invalid input grid")
    return ((a<0)<<31)+(power<<23)+tail


def floats(rows):
    grid=np.asarray(rows,dtype=object)
    data=np.fromiter((encode(x) for x in grid.flat),np.uint32,count=grid.size)
    return data.view(np.float32).reshape(grid.shape)


def integer(x):
    p,q=float(x).as_integer_ratio()
    require(I%q==0,"nonbinary payload")
    return p*(I//q)


@contextmanager
def build():
    with TemporaryDirectory() as root:
        win=os.name=="nt"
        name=Path(root)/("test.dll" if win else "test.so")
        args=["-std=c++17","-O3","-mavx2","-fno-fast-math","-ffp-contract=off",
              "-static" if win else "-fPIC","-shared"]
        subprocess.run(["g++",*args,str(KERNEL),"-o",str(name)],check=True)
        lib=ct.CDLL(str(name))
        i,u=ct.c_int,ct.c_uint64
        f=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
        U=np.ctypeslib.ndpointer(dtype=np.uint64,flags="C_CONTIGUOUS")
        lib.front_eval.argtypes=[i,i,i]+[f]*8
        lib.front_eval.restype=i
        lib.raw_last.argtypes=[i,i,i,i,u,U]+[f]*6
        lib.raw_last.restype=i
        try:
            yield lib,dict(flags=args,compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0])
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def selected(w,fr):
    if len(w["E"])==64:
        yield from terminal_audit.cases(fr)
        for q,axes,rivals,gap in terminal_near.cells(fr):
            yield axes,rivals
        return
    n=len(w["E"])
    for q in range(n):
        for choices in product(test_terminal.sets(n),repeat=len(w["P"])-1):
            rows=choices+((q,),)
            m=max(map(max,rows))
            if m==max(map(min,rows)):
                yield rows,[r for r in range(n) if r!=m]


def run(lib,w,name):
    k,n,d=checker.validate(w)
    fr=fp.front(w)
    mats={key:floats(value) for key,value in w.items()}
    native=[np.empty(shape,np.float32) for shape in ((n,d),(n,k,n),(k,n,d))]
    rtn=lib.front_eval(k,n,d,*(mats[h] for h in "EPQKV"),*native)
    require(rtn==0,"front value")
    for got,reference in zip(native,fr,strict=True):
        require(np.array_equal(got,floats(reference)),"wrong front values")
    counts=Counter(front=sum(mat.size for mat in native))
    for axes,rivals in selected(w,fr):
        q=axes[-1][0]
        m=max(map(max,axes))
        s=fr[1][q]
        low=max(min(s[i][a] for a in row) for i,row in enumerate(axes))
        high=max(max(s[i][a] for a in row) for i,row in enumerate(axes))
        h=[[[0,0] for t in range(n)] for i in range(k)]
        for i,row in enumerate(axes):
            for t in row:
                h[i][t]=[fp.exp_neg(fp.rn(s[i][t]-max(b,s[i][t]))) for b in (high,low)]
        read=[m,*rivals]
        raw=np.full((n,4),np.nan,dtype=np.float32)
        mask=np.asarray([sum(1<<t for t in row) for row in axes],np.uint64)
        status=lib.raw_last(k,n,d,q,sum(1<<t for t in read),mask,floats(h),
                            native[0],native[2],mats["O"],mats["U"],raw)
        require(status==0,"interval status")
        y=terminal._box(w,fr,axes)
        out={}
        for j in range(n):
            if j not in read:
                require(np.isnan(raw[j]).all(),"wrote unrequested direction")
                continue
            parts=list(map(integer,raw[j]))
            col=[row[j] for row in w["U"]]
            for up in (False,True):
                vector=[bounds[int(up!=(v<0))] for bounds,v in zip(y,col,strict=True)]
                old=fp.dot(vector[:-1],col[:-1])
                last=fp.rn(vector[-1]*col[-1],I)
                offset=2*int(up)
                require((old,last)==tuple(parts[offset:offset+2]),"native final operands")
            out[j]=[fp.rn(parts[0]+parts[1]),fp.rn(parts[2]+parts[3])]
            counts["end_operands"]+=4
        first=[j for j in rivals if out[j][0]>out[m][1]]
        ties=[j for j in rivals if out[m][0]==out[m][1]==out[j][0]==out[j][1]]
        expected=None
        if first:
            expected=-1-first[0]
        elif all(out[m][0]>out[j][1] for j in rivals):
            expected=0
        elif ties and all(out[m][0]>=out[j][1] for j in rivals):
            expected=1+ties[0]
        require(terminal.decide(w,fr,axes,rivals)==expected,"direction agreement")
        counts["calls"]+=1
        counts["varying"]+=int(low!=high)
        counts["tie"]+=int(expected is not None and expected>0)
    return dict(name=name,counts=dict(counts))


def audit():
    files=[KERNEL,Path(__file__),*(Path(m.__file__) for m in
             (terminal,terminal_audit,terminal_near,test_terminal,fp,checker,small))]
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in files}
    models=[]
    with build() as (lib,meta):
        for seed in (123,17194,1951):
            models.append(run(lib,checker.load_official(seed),str(seed)))
        models.append(run(lib,small.synthetic(64,5,32,0)[0],"untrained-synthetic"))
        for k in (3,4,5):
            models.append(run(lib,small.synthetic(3,k,4,1)[0],f"small-{k}"))
        tied=test_terminal.tie_model()
        tied["P"]=[[0,0] for i in range(3)]
        models.append(run(lib,tied,"ties"))
        # Subnormal linear forms, opposite-sign cancellation and graded underflow.
        tiny=test_terminal.tie_model()
        tiny["E"]=[[1,2],[-2,1],[1,-1],[3,-1]]
        tiny["P"]=[[0,0] for i in range(3)]
        tiny["V"]=tiny["O"]=[[I,0],[0,I]]
        models.append(run(lib,tiny,"subnormal"))
    counts=Counter()
    for m in models:
        counts.update(m["counts"])
    require(hashes=={p.name:sha256(p.read_bytes()).hexdigest() for p in files},"source changed")
    return dict(sources=hashes,build=meta,models=models,total=dict(counts))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    packet=audit()
    if args.output:
        with args.output.open("x",encoding="utf8",newline="\n") as f:
            json.dump(packet,f,indent=2)
    else:
        require(packet==json.loads((HERE/"results"/"terminal_native.json").read_bytes()),"audit drift")
    print(packet["total"])
