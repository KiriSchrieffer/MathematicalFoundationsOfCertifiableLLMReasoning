"""Independent primitive-level sparse verification tests on abstract integer tables.

No training, model creation, model loading or prior F0 lookup. Raw integer
fields are deliberately not asserted to be realizable readout coefficients.
"""
from collections import Counter
from ctypes import c_void_p
from itertools import product
from types import SimpleNamespace
from hashlib import sha256

import numpy as np

from ...fast import engine as e, box

Q=1<<44
LOW=(1<<32)-1
MASK=(1<<64)-1


def check(test, note):
    if not test:
        raise AssertionError(note)


def addresses(parts):
    return (c_void_p*len(parts))(*(a.ctypes.data for a in parts))


def refresh(model):
    a,b,C,E,d=model.t.parts[:5]
    parts=(a,b,C,E,d)
    check(np.array_equal(C,C.swapaxes(1,2)) and np.array_equal(E,E.swapaxes(0,3)),"loss symmetry")
    if getattr(model.lib,"cached",False):
        parts=(*parts,np.ascontiguousarray(a.swapaxes(1,2)),np.ascontiguousarray(b.swapaxes(0,3)))
    model.t.parts=parts
    model.t.ptrs=addresses(parts)
    return model


def fixture(lib,k,v,mode="blank",seed=0):
    a=np.zeros((v,v,v),np.int64)
    b=np.zeros((v,k,v,v),np.int64)
    C=np.zeros_like(a)
    E=np.zeros_like(b)
    d=np.full((k,2),Q,np.int64)
    h=np.full((v,k,v,2),Q,np.int64)
    if mode in ("mixed","limit"):
        rng=np.random.Generator(np.random.PCG64(seed))
        scale=64 if mode=="mixed" else (1<<50)
        a=rng.integers(-scale,scale+1,a.shape,dtype=np.int64)
        a-=a.swapaxes(1,2).copy()
        b=rng.integers(-scale,scale+1,b.shape,dtype=np.int64)
        b-=b.swapaxes(0,3).copy()
        if mode=="mixed":
            # Floor of the opposite sign need not be the negative floor.
            for i in range(v):
                a[:,i,:i]-=rng.integers(0,2,(v,i))
                b[i,:,:,:i]-=rng.integers(0,2,(k,v,i))
        C[:]=rng.integers(0,9,C.shape) if mode=="mixed" else Q
        E[:]=rng.integers(0,5,E.shape) if mode=="mixed" else Q
        C[:]=np.maximum(C,C.swapaxes(1,2))
        E[:]=np.maximum(E,E.swapaxes(0,3))
        d=np.sort(rng.integers(0,2*Q+1,d.shape,dtype=np.int64),axis=-1)
        h=np.sort(rng.integers(0,Q+1,h.shape,dtype=np.int64),axis=-1)
        if mode=="limit":
            d[:]=[2*Q,2*Q]
            h[:]=Q
            a[:,0,1],a[:,1,0]=-128*Q,128*Q
            b[0,:,:,1],b[1,:,:,0]=-128*Q,128*Q
    if mode in ("high","blank","probe","edge"):
        if mode=="high":
            a[:]=(np.arange(v)[:,None]-np.arange(v)[None,:])*32
        if mode=="probe":
            # Rival 0 depends on row; rival 1 depends on the last free slot.
            b[v-1,0,:,0]=np.arange(v)*16-8
            b[v-1,1,:,1]=np.arange(v)*17-17
            b[0,0,:,v-1]=-b[v-1,0,:,0]
            b[1,1,:,v-1]=-b[v-1,1,:,1]
        if mode=="edge":
            b[v-1,0,:,0]=np.resize(np.array([-17,-16,-15,15,16,17]),v)
            b[0,0,:,v-1]=-b[v-1,0,:,0]-1
            if v>2:
                a[:,v-1,1:v-1]=32
                a[:,1:v-1,v-1]=-32
    parts=(a,b,C,E,d)
    return refresh(SimpleNamespace(lib=lib,t=SimpleNamespace(k=k,v=v,d=2,parts=parts,
                p=5,scores=np.zeros((v,k,v),np.int64)))),h


def leaf_key(tokens):
    k=len(tokens)
    m=max(tokens)
    f=k-1 if tokens[-1]==m else tokens.index(m)
    candidates=list(range(k-1))
    if k>3 and f in candidates:
        candidates.remove(f)
    i,j=candidates[-2:]
    fixed=[t for pos,t in enumerate(tokens[:-1]) if pos not in (i,j)] + [0,0]
    return 4096*(5*m+f)+64*fixed[0]+fixed[1],tokens[i],tokens[j]


def oracle(model,h,q):
    """Literal Cartesian enumeration, including every direction separately."""
    a,b,C,E,intervals=model.t.parts[:5]
    k,v=model.t.k,model.t.v
    memo={}
    def direction(target, rival, pos, token, m):
        key=(target,rival,pos,token,m)
        if key not in memo:
            s=int(a[q,target,rival])-int(C[q,target,rival])
            coeff=min(s*int(t) for t in intervals[pos])//Q
            coeff+=int(b[target,pos,token,rival])-int(E[target,pos,token,rival])
            memo[key]=min(coeff*int(t) for t in h[m,pos,token])//Q
        return memo[key]
    result={}
    for prefix in product(range(v),repeat=k-1):
        x=prefix+(q,)
        m=max(x)
        unresolved=reverse=0
        for j in range(v):
            if j==m:
                continue
            f=sum(direction(m,j,i,t,m) for i,t in enumerate(x))
            r=sum(direction(j,m,i,t,m) for i,t in enumerate(x))
            check(f+r<=0,"abstract sign premise")
            if f<16: unresolved |= 1<<j
            if r>=16: reverse |= 1<<j
        U=leaf_key(x)
        check(U not in result,"key encoding collision")
        result[U]=unresolved,reverse,x
    return result


def primitive(model,q,h,rows):
    check(len(model.t.parts)>=(9 if getattr(model.lib,"gate",False) else
          7 if getattr(model.lib,"cached",False) else 5),"pointer layout")
    table=np.asarray(rows,np.uint64).reshape(-1,4)
    tally=np.zeros(4,np.int64)
    status=model.lib.replay_sparse(model.t.k,model.t.v,q,model.t.ptrs,h,len(table),table,tally)
    return status,tuple(map(int,tally))


def verify_actions(model,h,q,counter,stamp):
    k,v=model.t.k,model.t.v
    cells=oracle(model,h,q)
    generated,counts=e.propose_one(model,q,h)
    tally=e.replay_one(model,q,h,generated)
    stamp.update(len(generated).to_bytes(8,"little"))
    stamp.update(generated)
    stamp.update(tally)
    negatives=band=nb=0
    for raw,X,Y,jobs in generated.tolist():
        key,w=raw&LOW,raw>>32
        xs=[i for i in range(v) if X>>i&1]
        ys=[i for i in range(v) if Y>>i&1]
        check(X.bit_count()==len(xs)>0 and Y.bit_count()==len(ys)>0,"out of domain")
        pending=0
        decoded=set(product(*box.axes([raw,X,Y,jobs],k,q)))
        for u,t in product(xs,ys):
            low,back,actual=cells.pop((key,u,t))
            decoded.remove(actual)
            pending|=low
            if w:
                check(back>>(w-1)&1 and not jobs,"bad reverse witness")
                negatives+=1
            else:
                check(low and not back,"unnecessary terminal or missed reverse")
                band+=1
        check(not decoded,"surplus decoded atoms")
        if not w:
            check(jobs==pending and jobs,"pending is not the blocker union")
            nb+=1
    check(all(not low and not back for low,back,_ in cells.values()),"omitted non-positive atoms")
    check(tally.tolist()==[v**(k-1),negatives,band,nb],"reconstructed volume")
    check(counts[:3].tolist()==[v**(k-1),negatives,band],"generator volume")
    counter.update(dict(queries=1,slices=int(counts[5]),atoms=v**(k-1),reverse=negatives,
                        terminal=band,omitted=len(cells),rectangles=len(generated)))


def challenge_masks(lib,counter):
    """Accept iff each individual selected claim and its complement are legal.

    Every outside point is covered by an explicit singleton with all directions
    deferred. This isolates exactly what the native verifier accepts or rejects.
    """
    for mode in ("blank","probe","mixed","edge"):
        k,v,q=3,3,2
        model,h=fixture(lib,k,v,mode,641)
        data=oracle(model,h,q)
        key=next(iter(data))[0]
        check({key}=={u[0] for u in data},"sole slice expected")
        for x,y in product(range(1,8),repeat=2):
            chosen=[(i,j) for i,j in product(range(v),repeat=2) if x>>i&1 and y>>j&1]
            other=[[key,1<<i,1<<j,3] for i,j in product(range(v),repeat=2) if (i,j) not in chosen]
            needed,possible=0,3
            for i,j in chosen:
                pending,rev,_=data[key,i,j]
                needed|=pending
                possible&=rev
            status,_=primitive(model,q,h,other)
            check((status==0)==(not needed),("complement",mode,x,y,status,needed))
            counter["omission_queries"]+=1
            for tag,job in product((0,1,2,3,4,0xffffffff),(*range(9),1<<63,MASK)):
                rows=[[key+(tag<<32),x,y,job],*other]
                status,_=primitive(model,q,h,rows)
                positive=(tag==0 and job in (1,2,3) and (needed & ~job)==0)
                negative=(1<=tag<=2 and job==0 and (possible>>(tag-1))&1)
                check((status==0)==bool(positive or negative),
                      ("block decision",mode,x,y,tag,job,status,needed,possible))
                counter["tag_queries"]+=1
                counter["tag_accepted"]+=int(status==0)
                counter["superset_accepted"]+=int(status==0 and positive and job!=needed)
                counter["required_missing"]+=int(tag==0 and job in (1,2,3) and needed&~job!=0)
            # Malformed geometry. No reserved token, spare index or overlap is legal.
            leaf=[key,x,y,3]
            for trial in ((key+1,x,y,3),(key-1,x,y,3),(key,x|8,y,3),(key,x,y|8,3),
                          (key,0,y,3),(key,x,0,3),(key,x,y,0)):
                check(primitive(model,q,h,[trial,*other])[0]!=0,"malleable slice")
                counter["malformed"]+=1
            check(primitive(model,q,h,[leaf,leaf,*other])[0]!=0,"overlapping evidence")
            counter["malformed"]+=1


def high_bit(lib,counter):
    # Exercise the entire V=64 bit width and maximal K, with analytic
    # reference signs. The score order here certifies exactly m==63.
    for k in (3,4,5):
        v=64
        model,h=fixture(lib,k,v,"high")
        for q in (0,31,63):
            rows,ct=e.propose_one(model,q,h)
            tally=e.replay_one(model,q,h,rows)
            negative=0 if q==63 else 63**(k-1)
            check(tally.tolist()==[64**(k-1),negative,0,0],"large slice signs")
            check(ct[1]==negative and not np.any(rows[:,3]),"large mask")
            check(all(((raw>>32) in range((raw&LOW)//20480+2,65)) for raw in rows[:,0].tolist()),
                  "wrong big-index reverse")
            counter["large_queries"]+=1
            counter["large_input_count"]+=64**(k-1)
            counter["large_tables_resized"]+=int(len(rows)>4096)
            if q<63:
                bad=rows.copy()
                bad[0,0]=np.uint64((int(rows[0,0])&LOW)+(65<<32))
                check(primitive(model,q,h,bad)[0]!=0,"witness outside vocabulary")
                bad=rows.copy()
                bad[0,0]=np.uint64((int(rows[0,0])&LOW)+(64<<32))
                check(primitive(model,q,h,bad)[0]==0,"valid other witness 63")
                bad=rows.copy()
                bad[[0,-1]]=bad[[-1,0]]
                check(primitive(model,q,h,bad)[0]!=0,"wrong slice order")
                counter["high_mutations"]+=3


def run(lib):
    check(not lib.gate,"non-gated fixtures")
    counter=Counter()
    stamp=sha256()
    for k,v in product((3,4,5),(2,3,5,7)):
        for j,mode in enumerate(("blank","probe","mixed","mixed","limit","edge")):
            model,h=fixture(lib,k,v,mode,117+k*1009+v*401+j)
            for q in range(v):
                verify_actions(model,h,q,counter,stamp)
    challenge_masks(lib,counter)
    high_bit(lib,counter)
    return dict(counter,digest=stamp.hexdigest())


if __name__=="__main__":
    with e.build() as lib:
        print(lib.meta["sources"])
        print(run(lib))
