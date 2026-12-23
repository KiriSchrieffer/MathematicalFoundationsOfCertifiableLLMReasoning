"""Untrusted packet encoder. Only the declarative constants are shared with rankcheck."""
from ..rankcheck.rules import (MAGIC,MATRICES,KERNEL,GRAPH,LANGUAGE,SCHEMA,
             RAW_LIMIT,FILE_LIMIT,LINE_LIMIT,MAX_WORDS,MAX_POINTS,MAX_STATES,MAX_STATE_TOTAL,
             MAX_UNDECIDED,MAX_TYPES,MAX_OPEN_ROOTS,LIMITS,EXTRA_LIMIT)
from pathlib import Path
from hashlib import sha256
from contextlib import contextmanager
import json,struct,tempfile,os


def ensure(ok,reason):
    if not ok:raise ValueError(reason)


def digest(data):return sha256(data).hexdigest()


def wire(obj):return json.dumps(obj,separators=(",",":"),allow_nan=False).encode("ascii")


def put(path,data):
    path=Path(path)
    if path.exists():
        ensure(path.read_bytes()==data,"existing file differs")
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("xb") as f:f.write(data)


def pack(W):
    k,v,d=len(W["P"]),len(W["E"]),len(W["E"][0])
    ensure(set(W)==set(MATRICES),"matrices")
    raw=bytearray(struct.pack("<8s4H",MAGIC,k,v,d,7))
    for x in MATRICES:
        h={"E":v,"P":k}.get(x,d)
        cols=v if x=="U" else d
        a=W[x]
        ensure(a.shape==(h,cols) and a.dtype.str=="<f4","weight encoding")
        raw+=a.tobytes(order="C")
    return bytes(raw)


class Network:
    def __init__(self,path):
        if type(path) is bytes:buf=path
        else:
            with Path(path).open("rb") as f:buf=f.read(RAW_LIMIT+1)
        ensure(16<=len(buf)<=RAW_LIMIT,"length")
        magic,k,v,d,A=struct.unpack("<8sHHHH",buf[:16])
        ensure(magic==MAGIC and A==7 and 2<=k<=20 and 2<=v<=128 and 1<=d<=64,"model size")
        self.k,self.v,self.d=k,v,d
        self.weights={}
        offset=16
        canon=bytearray()
        for name in MATRICES:
            h=v if name=="E" else k if name=="P" else d
            r=v if name=="U" else d
            mat=[]
            for _ in range(h):
                row=[]
                for val, in struct.iter_unpack("<f",buf[offset:offset+4*r]):
                    a,b=val.as_integer_ratio()
                    ensure(abs(a)<=8*b,"magnitudes")
                    integer=(a<<149)//b
                    canon+=integer.to_bytes(20,"little",signed=True)
                    row.append(integer)
                ensure(len(row)==r,"short matrix")
                mat.append(row)
                offset+=4*r
            self.weights[name]=mat
        ensure(offset==len(buf),"trailing weights")
        self.raw=digest(buf)
        self.grid=digest(canon)
        self.head=["B",SCHEMA,GRAPH,KERNEL,LANGUAGE,[k,v,d],self.raw,self.grid]


class Stream:
    def __init__(self,out,limit):
        self.out=out
        self.limit=limit
        self.whole=sha256()
        self.rows=0
        self.size=0
    def row(self,values):
        raw=wire(values)+b"\n"
        self.size+=len(raw)
        ensure(len(raw)<=LINE_LIMIT and self.size<=self.limit,"packet too large")
        self.rows+=1
        self.out.write(raw)
        self.whole.update(raw)
    def seal(self):
        self.row(["END",self.rows,self.whole.hexdigest()])
        return self.whole.hexdigest()


@contextmanager
def stream(path,limit=FILE_LIMIT):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    # A failed generation never creates a valid-looking partial artifact.
    with tempfile.TemporaryDirectory() as folder:
        partial=Path(folder)/"packet.tmp"
        with partial.open("xb") as dest:
            s=Stream(dest,limit)
            yield s
            dest.flush()
            os.fsync(dest.fileno())
        # Exclusive creation works on filesystems without hard links.
        put(path,partial.read_bytes())
