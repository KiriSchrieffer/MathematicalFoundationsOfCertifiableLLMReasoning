"""Frozen deploy.tile_data and referee.policy._origin, now also accepting shape (5,5).

Import compatibility only. No changes to either algorithm or C++ kernel.
"""
from ..information.deploy import require,check,sha256,f,np,N
from ..information.referee.policy import _need,_wire,_INT,_layout,SCOPE,struct

SHAPES=((8,8),(3,5),(5,5))


def tile_data(lib,model,shape):
    a,b=shape
    require(shape in SHAPES and (model.t.k,model.t.v)==(4,64),"cohort")
    table=[]
    sizes=[]
    covered=0
    locations=[]
    currents=sha256()
    for q in range(64):
        z=f.sc.enclosure(model.lib,model.t,q)
        capacity=1024
        counts=np.zeros(2,np.int64)
        for repeat in range(2):
            data=np.empty((capacity,7+a+b),np.int64)
            n=lib.blocks(q,a,b,model.t.ptrs,z,capacity,data,counts)
            require(0<=n<=64**4,"table capacity")
            if n<=capacity:break
            capacity=n
        check(n<=capacity,"unstable output")
        rowcnt,bad=counts.tolist()
        sizes.append(rowcnt)
        covered+=(rowcnt-bad)*a*b
        old=None
        start=len(table)
        currents.update(counts)
        currents.update(data[:n])
        for row in data[:n].tolist():
            if row[0]!=old:
                require(old is None or row[0]>old,"invalid active sequence")
                old=row[0]
                table.append([])
                locations.append((q,*row[:6]))
            require((q,*row[:6])==locations[-1],"tile key")
            table[-1].append((row[6],tuple(row[7:7+a]),tuple(row[7+a:])))
        require(len(table)-start==bad<=rowcnt,"tile count")
    meta=dict(roots=sum(sizes),dirty=len(table),shape=shape,initial=covered,scope=sum(sizes)*a*b,
              excluded=N-sum(sizes)*a*b,signature=currents.hexdigest(),rows=sizes,
              directions=sum(map(len,table)))
    require(meta["scope"]<=N and covered+len(table)*a*b==meta["scope"],"conservation")
    return meta,table,locations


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
