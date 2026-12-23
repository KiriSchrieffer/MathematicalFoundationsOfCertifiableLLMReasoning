"""Bounded, strict input decoding. Untrusted input never supplies filenames or native code."""
from .rules import (MAGIC,MATRICES,SCHEMA,GRAPH,KERNEL,LANGUAGE,PANELS,RAW_LIMIT,
                    FILE_LIMIT,LINE_LIMIT,INFLATE_LIMIT,MAX_ITEM)
from pathlib import Path
from hashlib import sha256
import base64,binascii,io,json,os,stat,struct,sys,zlib


class Rejected(Exception):pass
class Unsupported(Exception):pass


def need(ok,reason):
    if not ok:raise Rejected(reason)


def require(ok,reason):
    if not ok:raise Unsupported(reason)


def uint(x,maximum=MAX_ITEM):
    need(type(x) is int and 0<=x<=maximum,"unsigned integer outside profile")
    return x


def vector(x,length=None):
    need(type(x) is list and (length is None or len(x)==length),"wrong record length")
    return x


def digest(data):
    return sha256(data).hexdigest()


def encode(x):
    return json.dumps(x,separators=(",",":"),allow_nan=False,ensure_ascii=True).encode("ascii")


def matches(x,y,reason):
    # Equality of Python numbers conflates True, 1.0 and 1. Only canonical bytes count.
    need(encode(x)==encode(y),reason)


def capped(file,cap):
    if isinstance(file,bytes):
        need(len(file)<=cap,"file too large")
        return io.BytesIO(file)
    path=Path(file)
    st=path.stat()
    need(stat.S_ISREG(st.st_mode) and 0<st.st_size<=cap,"not a bounded regular file")
    handle=path.open("rb")
    try:
        info=os.fstat(handle.fileno())
        need(stat.S_ISREG(info.st_mode) and 0<info.st_size<=cap,"unexpected opened file")
        return handle
    except BaseException:
        handle.close()
        raise


def integer(s):
    need(len(s)<=39 and s[0]!="-","invalid integer grammar")
    return uint(int(s))


def invalid(_):
    raise Rejected("only integer/string arrays are permitted")


def record(raw):
    need(raw.endswith(b"\n") and b"\r" not in raw and len(raw)<=LINE_LIMIT,"missing LF or line too long")
    # Bound depth and component count before materializing the JSON tree.
    depth=0
    need(raw.count(b",")<=200000 and raw.count(b'"')<=50000 and b"\\" not in raw,"too many components or escape")
    need(b"{" not in raw and b"}" not in raw,"object not permitted")
    for c in raw.split(b'"')[::2]:
        if b"[" not in c and b"]" not in c:continue
        for t in c:
            if t==91:depth+=1
            if t==93:depth-=1
            need(0<=depth<=12,"excess nesting")
    need(depth==0,"unmatched bracket")
    try:
        obj=json.loads(raw.decode("ascii"),parse_int=integer,parse_float=invalid,
                       parse_constant=invalid,object_pairs_hook=invalid)
    except (ValueError,UnicodeError,RecursionError) as exc:
        raise Rejected("invalid canonical JSON") from exc
    def check(v):
        if type(v) is list:
            for u in v:check(u)
        elif type(v) is str:
            need(v.isascii() and v.isprintable(),"invalid text")
        else:uint(v)
    check(obj)
    need(type(obj) is list and encode(obj)+b"\n"==raw,"noncanonical JSON form")
    return obj


class Reader:
    def __init__(self,data,cap=FILE_LIMIT):
        self.source=data
        self.limit=cap
        self.f=None
        self.count=0
        self.bytes=0
        self.hash=sha256()
        self.closed=False
    def __enter__(self):
        self.f=capped(self.source,self.limit)
        return self
    def __exit__(self,*args):
        self.f.close()
    def next(self,kind,maxsize=LINE_LIMIT):
        need(not self.closed,"already sealed")
        raw=self.f.readline(min(self.limit-self.bytes+1,maxsize+1))
        self.bytes+=len(raw)
        need(0<len(raw)<=maxsize and self.bytes<=self.limit,"truncation or size limit")
        r=record(raw)
        need(r and r[0]==kind,"unexpected frame, expected "+kind)
        self.hash.update(raw)
        self.count+=1
        return r
    def finish(self):
        seal=["END",self.count,self.hash.hexdigest()]
        matches(self.next("END",200),seal,"trailer binding")
        need(not self.f.read(1),"trailing bytes")
        self.closed=True
        return self.hash.hexdigest()


def octets(s):
    need(type(s) is str,"base64 expected")
    try:raw=base64.b64decode(s,validate=True)
    except (ValueError,binascii.Error) as e:raise Rejected("invalid base64") from e
    need(base64.b64encode(raw).decode("ascii")==s,"base64 padding")
    return raw


def payload(text,bound=INFLATE_LIMIT):
    data=octets(text)
    codec=zlib.decompressobj()
    try:block=codec.decompress(data,min(bound,INFLATE_LIMIT)+1)
    except zlib.error as exc:raise Rejected("invalid compressed block") from exc
    need(len(block)<=min(bound,INFLATE_LIMIT) and codec.eof and
         not codec.unconsumed_tail and not codec.unused_data,"compressed size or suffix")
    return block


def size_supported(k,v,d,template=False):
    if template:return k==3 and 3<=v<=63 and d in (4,16,64)
    return (k,v,d) in PANELS or (2<=k<=5 and 2<=v<=12 and d in (1,2,4,8,16,32,64))


def units(x,weight=True):
    e=(x>>23)&255
    need(e<255,"nonfinite parameter")
    n=int((x&0x7fffff)+(0x800000 if e else 0))<<max(e-1,0)
    max_abs=8 if weight else 1<<38
    require(n<=max_abs<<149,"binary32 range not covered")
    return -n if x>>31 else n


class Weights:
    def __init__(self,path,expected=None,template=False):
        import numpy as np
        require(sys.byteorder=="little","little endian host required")
        with capped(path,RAW_LIMIT) as f:raw=f.read(RAW_LIMIT+1)
        need(16<=len(raw)<=RAW_LIMIT,"weight size")
        self.sha=digest(raw)
        if expected is not None:need(expected==self.sha,"external weight digest")
        magic,k,v,d,parts=struct.unpack_from("<8s4H",raw)
        need(magic==MAGIC and parts==7,"weight header")
        require(size_supported(k,v,d,template),"unsupported shape")
        self.k,self.v,self.d=k,v,d
        self.shape=(k,v,d)
        self.arrays={}
        self.ints={}
        packed=sha256()
        offset=16
        for t in MATRICES:
            height,width=({"E":v,"P":k}.get(t,d),v if t=="U" else d)
            end=offset+4*height*width
            need(end<=len(raw),"truncated matrix")
            cell=np.frombuffer(raw,dtype="<u4",count=height*width,offset=offset).reshape(height,width)
            out=[[units(number) for number in row] for row in cell.tolist()]
            for row in out:
                for number in row:packed.update(number.to_bytes(20,"little",signed=True))
            self.arrays[t]=cell.view("<f4")
            self.ints[t]=out
            offset=end
        need(offset==len(raw),"matrix boundary")
        self.grid=packed.hexdigest()
        self.domain=v**k
        self.header=["B",SCHEMA,GRAPH,KERNEL,LANGUAGE,[k,v,d],self.sha,self.grid]
