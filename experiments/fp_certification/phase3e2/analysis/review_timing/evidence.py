"""Read-only trial receipts; rebuild the delivered strict complement from certificate bytes.
No import from the original proof, timing, aggregation, or active testing code.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "MKL_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
from collections import Counter
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import csv
import ctypes
import gzip
import json
import math
import struct
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
DATA=BASE/"results"/"confirm_v1"
RANK=HERE.parent/"review_rank"
LOCK="49f8b9f840d29ad973b19faf17292a426879d81b78ac7a59df9bb42db12fee47"
MEASURE="30cb4dffa20f6e00a1ff43f9dae0d371a87a6abc9d8a89361a75b8342ec5ed24"
TIMED="6152bc97a7dbd88af190521f361d4b18d1b90eb35b4613551a60534968b81e9a"
SUMMARY="ddca3cd72da9e98987ff32e45130a91b7899cc6387c1f6719d39b67806641def"
RANKED="eb7c7f2080fa2333cb8ff06435274ef9130c0bacca912ed094762dac97d96ad3"
SUITES={"4-64":(61001,96),"5-64":(62001,32),"10-64":(63001,32),
        "20-64":(64001,32),"10-128":(65001,16)}
GRAPH="binary32-RN-even-gradual-ordered-dot-no-fma-crsqrt-crexp-last-query-strict"
SCAN="F-binary32-rne-gradual-sum-left-mul-add-separate-crsqrt-crexp-last-max-strict"
RULE="S1-T44-first-max-slices-complement-exception-ordered-interval-v1-column"


def check(condition,why):
    if not condition:raise ValueError(why)


def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=2e-13,abs_tol=3e-13)


def pin():
    if os.name=="nt":
        from ctypes import wintypes
        lib=ctypes.WinDLL("kernel32",use_last_error=True)
        lib.GetCurrentProcess.restype=wintypes.HANDLE
        lib.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
        p,s=ctypes.c_size_t(),ctypes.c_size_t()
        check(lib.GetProcessAffinityMask(lib.GetCurrentProcess(),ctypes.byref(p),ctypes.byref(s))
              and p.value==1<<16,"the reviewer must run on logical CPU 16")
    else:
        check(os.sched_getaffinity(0)=={16},"review affinity")


def sha(x):return sha256(x).hexdigest()


def wire(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")


def read(path,expected=None):
    raw=path.read_bytes()
    check(expected is None or sha(raw)==expected,"changed bytes "+str(path))
    return raw


def load(path,expected=None):return json.loads(read(path,expected))


def save(path,data):
    check(path.resolve().is_relative_to(HERE),"output scope")
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():check(read(path)==data,"secondary drift "+str(path))
    else:
        with path.open("xb") as f:f.write(data)


def timestamp(s):return datetime.fromisoformat(s)


def table(path,expected=None):
    return list(csv.DictReader(BytesIOText(read(path,expected))))


def BytesIOText(raw):
    from io import StringIO
    return StringIO(raw.decode("utf-8-sig"))


def csv_rows(rows):
    from io import StringIO
    data=StringIO(newline="")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    writer=csv.DictWriter(data,fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return data.getvalue().encode("utf-8-sig")


def by_seed(k,seed,stream,arms):
    # Generate the order by permuting integer positions, not string arrays.
    seq=[20261222,stream,seed] if stream!=93 else [20261222,stream,k,seed]
    order=np.random.Generator(np.random.PCG64(seq)).permutation(len(arms))
    return [arms[int(i)] for i in order]


def grid(n):
    exponent=(n>>23)&255
    check(exponent<255,"invalid weight")
    mantissa=n&((1<<23)-1)
    if exponent:mantissa=(mantissa+(1<<23))<<(exponent-1)
    return -mantissa if n>>31 else mantissa


def training_model(path,info):
    raw=read(path,info["sha256"])
    k=int(info["entry"]["shape"].split("-")[0])
    w={}
    with np.load(BytesIO(raw),allow_pickle=False) as a:
        check(set(a.files)==set("EPQKVOU") and len(a.files)==7,"model matrices")
        for key in a.files:
            x=a[key]
            dims=(64 if key=="E" else k if key=="P" else 32,64 if key=="U" else 32)
            check(x.dtype.str=="<f4" and x.shape==dims and
                  sha(x.tobytes())==info["matrix_sha256"][key],"matrix "+key)
            w[key]=[[grid(n) for n in row] for row in x.view("<u4").tolist()]
    check(sha(wire(w))==info["weights"],"normalized weights")
    return info["weights"]


def member_ids(path,k,audit):
    t=load(path/"truth.json",audit["digests"]["truth.json"])
    if k==4:
        raw=read(path/"fail.npy",audit["digests"]["fail.npy"])
        check(sha(raw)==t["fail_sha256"] and t["graph"]==SCAN and t["weight_sha256"]==audit["weights"],"Q4 ID")
    else:
        block=read(path/"failed.npy.gz",audit["digests"]["failed.npy.gz"])
        check(sha(block)==t["archive"]["sha256"] and t["weights"]==audit["weights"],"Q5 ID")
        raw=gzip.decompress(block)
    f=BytesIO(raw)
    ids=np.load(f,allow_pickle=False)
    check(not f.read(1) and ids.dtype.str=="<u4" and ids.ndim==1 and
          len(ids)==audit["truth"]["failed"]==t["failed"] and
          64**k-len(ids)==audit["truth"]["strict"]==t["strict"] and
          np.all(ids<64**k) and np.all(ids[1:]>ids[:-1]),"bad member IDs")
    if k==5:check(t["archive"]["raw"]==sha(ids),"Q5 member bytes")
    ties=[]
    for row in audit["truth"]["ties"]:
        if row["highest"]:
            u=0
            for c in row["tokens"]:u=u*64+c
            ties.append(u)
    check(len(ties)==audit["truth"]["target_ties"] and
          len(ids)==len(ties)+audit["truth"]["wrong"],"target ties")
    return ids,sorted(ties)


@lru_cache(32768)
def members(mask):
    bits=[]
    while mask:
        low=mask&-mask
        bits.append(low.bit_length()-1)
        mask-=low
    return tuple(bits)


def unpack(raw,expected,f0,tie_ids):
    """Decode witness masks to sorted integer IDs. Reconcile strict/tie groups exactly."""
    k=expected["k"]
    header=wire(expected)
    n=int.from_bytes(raw[:4],"little")
    check(n==len(header) and raw[4:4+n]==header and k in (4,5),"packet header")
    pos=4+n
    observed=np.empty(len(f0),dtype="<u4")
    cursor=0
    ties=[]
    counts=Counter()
    terminal=Counter()
    for q in range(64):
        check(pos+8<=len(raw),"missing query header")
        rows,labels=struct.unpack_from("<II",raw,pos)
        pos+=8
        end=pos+32*rows
        check(0<=labels<=rows and end+2*labels<=len(raw),"packet length")
        declared=struct.unpack_from("<"+"h"*labels,raw,end)
        used=0
        legacy=-1
        arrays=struct.iter_unpack("<QQQQ",memoryview(raw)[pos:end])
        pos=end+2*labels
        for code,rows_mask,cols_mask,pending in arrays:
            key=code&0xffffffff
            witness=code>>32
            check(key>=legacy and 0<rows_mask and 0<cols_mask,"invalid ordering")
            if key!=legacy:
                legacy=key
                occupied=[0]*64
                prefix,tokens=divmod(key,4096)
                m,first=divmod(prefix,5)
                check(q<=m<64 and first<k and (q==m)==(first==k-1),"invalid pivot")
                i,j=[t for t in range(k-1) if t!=first][-2:]
                fixed=[t for t in range(k-1) if t!=i and t!=j]
                slots=divmod(tokens,64)
                check(k==5 or slots[-1]==0,"unexpected fixed coordinate")
                start=q
                for idx,t in enumerate(fixed):
                    c=slots[idx]
                    check(c<=m and (q==m or (c<m if t<first else c==m if t==first else True)),
                          "bad first-maximum class")
                    start+=c<<(6*(k-t-1))
                a=6*(k-i-1)
                b=6*(k-j-1)
                cap_i=1+m-int(q<m and i<first)
                cap_j=1+m-int(q<m and j<first)
            check(not rows_mask>>cap_i and not cols_mask>>cap_j,"mask outside root")
            first_axis=members(rows_mask)
            for r in first_axis:
                check(not (occupied[r]&cols_mask),"overlapping exceptional regions")
                occupied[r]|=cols_mask
            area=len(first_axis)*cols_mask.bit_count()
            if pending:
                check(not witness and not pending>>m&1 and used<labels,"terminal fields")
                v=declared[used]
                used+=1
                check(v==0 or (1<=abs(v)<=64 and abs(v)!=m+1 and (pending>>(abs(v)-1))&1),
                      "terminal label")
                tag="lose" if v<0 else "tie" if v>0 else "win"
                counts["band"]+=area
                counts["terminal_groups"]+=1
                terminal[tag+"_groups"]+=1
                terminal[tag+"_inputs"]+=area
                terminal[tag+"_singletons"]+=int(area==1)
                if not v:continue
            else:
                check(0<witness<=64 and witness!=m+1,"reverse witness")
                counts["reverse"]+=area
                counts["reverse_groups"]+=1
                v=-witness
            xs=[start+(x<<a)+(y<<b) for x in first_axis for y in members(cols_mask)]
            if v>0:ties.extend(xs)
            check(cursor+area<=len(f0),"oversized complement")
            observed[cursor:cursor+area]=xs
            cursor+=area
        check(used==labels,"unused labels")
    observed.sort()
    check(pos==len(raw) and cursor==len(f0) and np.array_equal(observed,f0) and
          sorted(ties)==tie_ids,"certificate and F0 membership mismatch")
    counts["ties"]=len(ties)
    counts["refuted"]=cursor-len(ties)
    counts["proved"]=expected["domain"]-cursor
    counts["inputs"]=expected["domain"]
    check(counts["reverse"]+terminal["lose_inputs"]==counts["refuted"]
          and sum(terminal[x+"_inputs"] for x in ("win","lose","tie"))==counts["band"],
          "three-way coverage")
    return counts,terminal,sha(observed)
