"""Reconstruct the five deterministic access-limited transcripts.

verify(folder, meta, table, locations, *, weight_sha256=None) -> JSON dictionary.

The only inputs beyond the recorded files are freshly rebuilt tile_data
outputs. Callers may bind the weight hash explicitly. This code shares no
selector, query, geometry, packing, replay or DP helper with the producer.
Only the trusted oracle below sees the score pairs. No F0 or outcome file.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import gzip
import json
import struct


METHODS=("Boolean","Four","Symbol","Middle","Signal")
SHAPES=((8,8),(3,5))
LABEL="S1 shared columns Q44 floor16"
SCOPE=64**4
_U32=struct.Struct("<I")
_ACTION=struct.Struct("<IBBBB")
_INT=struct.Struct("<qq")
_TOKEN=tuple(tuple(i for i in range(8) if m>>i & 1) for m in range(256))


def _need(condition,why):
    if not condition:
        raise ValueError(why)


def _wire(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")


def _document(path):
    _need(path.stat().st_size<=2**20,"excess metadata")
    raw=path.read_bytes()
    obj=json.loads(raw)
    _need(raw==_wire(obj),"noncanonical metadata")
    return obj,sha256(raw).hexdigest()


@lru_cache(maxsize=2)
def _layout(shape):
    """Reconstruct every block offset without enumerating 64**4 inputs."""
    a,b=shape
    sizes=[]
    first={}
    for q in range(64):
        count=0
        for m in range(q,64):
            # f=3 leaves coordinates 1 and 2 free, prefix coordinate 0 fixed.
            # f=0 also leaves 1 and 2 free. f=1 leaves 0 and 2. f=2 leaves 0 and 1.
            for f in ((3,) if q==m else (0,1,2)):
                nx=m+int(f in (0,3))
                ny=m+int(f!=2)
                nr,nc=nx//a,ny//b
                first[q,m,f]=(count,nr,nc)
                count+=nr*nc*(m+1 if q==m else 1)
        sizes.append(count)
    return tuple(sizes),first


def _origin(meta,table,locations):
    shape=tuple(meta["shape"])
    _need(shape in SHAPES and all(type(t) is int for t in shape),"unsupported tile shape")
    a,b=shape
    sizes,bases=_layout(shape)
    roots=sum(sizes)
    dirty=len(locations)
    _need(len(table)==dirty<=roots and roots*a*b<=SCOPE,"initial root count")
    counts=[0]*64
    direction_count=0
    previous=(-1,-1)
    for where in locations:
        _need(len(where)==7 and all(type(x) is int for x in where),"location representation")
        q,idx,m,f,u,x0,y0=where
        _need((q,m,f) in bases and (q,idx)>previous,"invalid or out-of-order location")
        start,nx,ny=bases[q,m,f]
        _need((0<=u<=m if q==m else u==m) and x0%a==y0%b==0 and
              0<=x0//a<nx and 0<=y0//b<ny,"outside induced axes")
        expected=start+((u if q==m else 0)*nx+x0//a)*ny+y0//b
        _need(expected==idx,"tile index mismatch")
        previous=q,idx
        counts[q]+=1
    digest=sha256()
    rowcode=struct.Struct("<"+"q"*(7+a+b))
    cursor=0
    for q,number in enumerate(counts):
        digest.update(_INT.pack(sizes[q],number))
        for root in range(cursor,cursor+number):
            where=locations[root]
            tile=table[root]
            _need(0<len(tile)<=63 and where[0]==q,"empty dirty tile")
            old=-1
            for opponent,x,y in tile:
                _need(type(opponent) is int and old<opponent<64 and opponent!=where[2],"bad direction")
                _need(len(x)==a and len(y)==b and min(x)+min(y)<16,"invalid stored direction")
                digest.update(rowcode.pack(*where[1:],opponent,*x,*y))
                old=opponent
                direction_count+=1
        cursor+=number
    computed=dict(roots=roots,dirty=dirty,shape=list(shape),initial=(roots-dirty)*a*b,
                  scope=roots*a*b,excluded=SCOPE-roots*a*b,signature=digest.hexdigest(),
                  rows=list(sizes),directions=direction_count)
    _need(_wire(computed)==_wire(meta),"root geometry or initial table drift")
    return shape


def _admissible_path(shape,L):
    # All comparisons use cross products. No call to the producer's path planner.
    n=list(shape)
    axes=[]
    caps=[]
    while max(n)>1:
        i=0 if n[1]==1 or (n[0]>1 and (1+(n[0]-1)//L)*n[1] <= (1+(n[1]-1)//L)*n[0]) else 1
        c=L*(L-1)+1
        if c in n and (1+(n[i]-1)//L)*(L**2+1)>(L+1)*n[i]:
            i=0 if n[0]==c else 1
        n[i]=1+(n[i]-1)//L
        axes.append(i)
        caps.append(n[i])
    return tuple(axes),tuple(caps)


def _parts(mask,L):
    symbols=_TOKEN[mask]
    slots=min(len(symbols),L)
    # The first remainder classes are the longer ones.
    q,r=divmod(len(symbols),slots)
    endpoints=[i*q+min(r,i) for i in range(slots+1)]
    return tuple(sum(1<<a for a in symbols[start:stop])
                 for start,stop in zip(endpoints,endpoints[1:]))


class _Oracle:
    """Trusted score holder. The decision loop only gets narrow callables."""
    def __init__(self,table):
        self._data=table
        self.queries=self.work=self.advice=self.signals=0

    def test(self,root,x,y):
        self.queries+=1
        sx,sy=_TOKEN[x],_TOKEN[y]
        terms=self._data[root]
        self.work+=len(terms)*(len(sx)+len(sy))
        # All omitted directions were certified at the initial full tile.
        # We evaluate occupied status independently of the weakest witness.
        for _,a,b in terms:
            if min(a[i] for i in sx)+min(b[j] for j in sy)<16:
                return False
        return True

    def _weak(self,root,x,y):
        sx,sy=_TOKEN[x],_TOKEN[y]
        opt=None
        for j,a,b in self._data[root]:
            i=min(sx,key=a.__getitem__)
            h=min(sy,key=b.__getitem__)
            gap=a[i]+b[h]
            if opt is None or (gap,j)<opt[:2]:
                opt=(gap,j,i,h,a,b)
        _need(opt[0]<16,"no occupied class for pure leaf")
        return opt

    def hint(self,root,x,y,axis,parts):
        self.advice+=1
        w=self._weak(root,x,y)[2+axis]
        # Return only the class index. The symbol and direction stay private.
        return next(i for i,p in enumerate(parts) if p>>w&1)

    def score_choice(self,root,x,y):
        self.signals+=1
        gap,_,_,_,a,b=self._weak(root,x,y)
        best=None
        for i,(symbols,values) in enumerate(((_TOKEN[x],a),(_TOKEN[y],b))):
            n=len(symbols)
            if n<=1:
                continue
            seq=sorted(symbols,key=lambda u:(values[u],u))
            base=values[seq[0]]
            safe=sum(values[u]-base>=16-gap for u in symbols)
            rng=values[seq[-1]]-base
            if best is not None and (safe*best[1],rng,n,-i)<=(best[0]*n,best[2],best[1],-best[3]):
                continue
            count=n-safe if safe else n//2
            part=sum(1<<u for u in seq[:count])
            best=(safe,n,rng,i,part)
        _need(best is not None,"signal applied to a singleton")
        return best[3],best[4]


def _strict_counter(record,name,expected):
    _need(type(record.get(name)) is int and record[name]==expected,"incorrect cost or count: "+name)


def _reconstruct(shape,n,rule,probe,hint,signal,stream,record):
    """Forward reconstruction in layer order. No recorded cut is a decision input."""
    a,b=shape
    hidden=rule in ("Boolean","Four","Symbol")
    L={"Boolean":2,"Four":4,"Symbol":max(shape)}.get(rule)
    axes,caps=_admissible_path(shape,L) if hidden else ((),())
    _need((hint is not None)==(rule in ("Four","Symbol")) and
          (signal is not None)==(rule=="Signal"),"wrong permission interface")
    # FIFO within each layer follows first insertion. Lists at earlier levels
    # can be released before processing deeper levels.
    layers=[[] for _ in range(len(axes) if hidden else a+b-2)]
    singleton=0
    mass=n*a*b
    cuts=0
    raw=bytearray()
    digest=sha256()
    curve=sha256(_U32.pack(mass))

    def flush():
        if raw:
            _need(stream.read(len(raw))==raw,"transcript differs from declared policy "+rule)
            digest.update(raw)
            raw.clear()

    def schedule(root,x,y,depth,initial=False):
        nonlocal mass,singleton
        good=probe(root,x,y)
        area=x.bit_count()*y.bit_count()
        if initial:
            _need(not good,"misclassified initial dirty root")
        if good:
            mass-=area
        elif area==1:
            singleton+=1
        else:
            if hidden:
                while depth<len(axes) and (y if axes[depth] else x).bit_count()<=caps[depth]:
                    depth+=1
            _need(0<=depth<len(layers),"live leaf outside nominal path")
            layers[depth].append((root,x,y))

    for root in range(n):
        schedule(root,(1<<a)-1,(1<<b)-1,0,True)
    for depth in range(len(layers)):
        queue=layers[depth]
        cursor=0
        while cursor<len(queue):
            root,x,y=queue[cursor]
            cursor+=1
            if hidden:
                axis=axes[depth]
                choices=_parts(y if axis else x,L)
                _need(len(choices)>=2,"trivial split")
                pick=0 if hint is None else hint(root,x,y,axis,choices)
                _need(0<=pick<len(choices),"bad hint")
                left=choices[pick]
            elif signal is not None:
                axis,left=signal(root,x,y)
            else:
                axis=int(x.bit_count()<y.bit_count())
                tokens=_TOKEN[y if axis else x]
                left=sum(1<<j for j in tokens[:len(tokens)//2])
            axis_mask=y if axis else x
            _need(left!=0 and left!=axis_mask and not left & ~axis_mask,"invalid expected cut")
            right=axis_mask^left
            x1,y1,x2,y2=(x,left,x,right) if axis else (left,y,right,y)
            # The selected witness direction may not be probed a second time
            # or abandoned for a different split. It is billed immediately.
            cuts+=1
            raw.extend(_ACTION.pack(root,x1,y1,x2,y2))
            schedule(root,x1,y1,depth+1)
            schedule(root,x2,y2,depth if hidden else depth+1)
            curve.update(_U32.pack(mass))
            if len(raw)>=32768:
                flush()
        layers[depth]=None
    flush()
    _need(stream.read(1)==b"","extra action bytes")
    _need(singleton==mass,"unsaturated leaf")
    _need(digest.hexdigest()==record["artifact"] and curve.hexdigest()==record["trace"],
          "artifact or coverage trace mismatch")
    _strict_counter(record,"cuts",cuts)
    _strict_counter(record,"terminal",mass)
    return dict(cuts=cuts,terminal=mass,log=digest.hexdigest(),profile=curve.hexdigest(),
                path=list(axes),budget_units=cuts)


def verify_method(folder,shape,table,name,record):
    _need(name in METHODS and tuple(shape) in SHAPES,"unknown policy")
    context=_Oracle(table)
    path=Path(folder)/(name+".gz")
    _strict_counter(record,"bytes",path.stat().st_size)
    _need(type(record.get("cuts")) is int and 0<=record["cuts"]<=len(table)*(shape[0]*shape[1]-1),
          "unbounded declared log")
    with gzip.open(path,"rb") as stream:
        data=_reconstruct(shape,len(table),name,context.test,
                 context.hint if name in ("Four","Symbol") else None,
                 context.score_choice if name=="Signal" else None,stream,record)
    expected=len(table)+2*data["cuts"]
    _need(context.queries==expected and context.advice==data["cuts"]*int(name in ("Four","Symbol"))
          and context.signals==data["cuts"]*int(name=="Signal"),"access counts")
    _strict_counter(record,"rechecks",expected)
    _strict_counter(record,"directional_visits",context.work)
    return dict(data,rechecks=expected,child_checks=2*data["cuts"],root_rechecks=len(table),
                occupancy_hints=context.advice,signal_queries=context.signals,directional_visits=context.work)


def verify(folder,meta,table,locations,*,weight_sha256=None):
    """Verify a single archived tile shape against trusted tile_data outputs.

    If weight_sha256 is omitted, report the weight digest declared by the seal.
    The calling audit must then bind it independently to the freshly loaded
    weight set. Runtime measurements cannot be inferred from an action log.
    """
    folder=Path(folder)
    shape=_origin(meta,table,locations)
    seal,key=_document(folder/"seal.json")
    origin,base=_document(folder/"origin.json")
    _need(origin==seal["settings"] and origin.get("graph")==LABEL,"origin graph or settings")
    _need(_wire(origin["initial"])==_wire(meta),"table metadata")
    _need(origin["location_hash"]==sha256(_wire(locations)).hexdigest(),"locations")
    w=origin["weight"]
    _need(type(w) is str and len(w)==64 and all(ch in "0123456789abcdef" for ch in w),"weight syntax")
    if weight_sha256 is not None:
        _need(w==weight_sha256,"unexpected weight digest")
    _need(set(seal["results"])==set(METHODS),"incorrect policy inventory")
    entries={name:verify_method(folder,shape,table,name,seal["results"][name]) for name in METHODS}
    _need(len({p["terminal"] for p in entries.values()})==1,"different terminal support")
    return dict(version="access-referee-v1",shape=list(shape),roots=meta["roots"],dirty=len(table),
                weight=w,weight_bound=weight_sha256 is not None,origin=base,seal=key,
                methods=entries,common_terminal=entries["Boolean"]["terminal"])
