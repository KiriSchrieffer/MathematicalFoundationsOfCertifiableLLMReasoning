"""Challenge serialized sparse proofs using manually assigned operator inputs.

The fixtures are raw value/range tables only, no network or model files.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import struct

import numpy as np

from ...fast import packet, engine as e
from ...fast.box import ExactBox
from ....phase3c import arithmetic as fp
from .geometry import check, fixture, refresh, leaf_key, LOW


def small(lib,k,v,kind):
    t,_=fixture(lib,k,v)
    a=t.t.parts[0]
    t.w={"test_table":[[k,v]]}
    t.values=np.zeros((k,v,2),np.float32)
    t.residual=np.zeros((v,2),np.float32)
    t.residual[:,0]=1
    t.front=(None,t.t.scores.tolist(),None)
    # Shape exposes one scalar readout direction and one optional residual.
    U=np.zeros((2,v),np.float32)
    if kind=="round":
        t.residual[:,1]=1
        U[0]=1
        U[1]=np.array([2**-24*((j+1)%3) for j in range(v)],np.float32)
    if kind in ("direction","mixed"):
        # The direction for 0 vs 1 follows the preassigned raw table.
        U[0]=np.arange(v,dtype=np.float32)
        a[:,0,1]=-32
        a[:,1,0]=32
        if kind=="mixed":
            a[:,v-1,:v-1]=32
            a[:,:v-1,v-1]=-32
    if kind=="variable":
        t.residual[:,0]=0
        for i in range(k-1):
            for j in range(v):
                t.values[i,j,0]=(-1)**i*(2*j-v+1)
        U[0]=np.arange(v,dtype=np.float32)
    t.raw=dict(O=np.eye(2,dtype=np.float32),U=U)
    return refresh(t)


def literal(t,x):
    # Every shifted exponential is exactly one; O is the identity.
    I=fp.ONE
    k=len(x)
    p=fp.rn(I,k)
    z=[0,0]
    for d in range(2):
        for i,tok in enumerate(x):
            term=fp.rn(int(float(t.values[i,tok,d]))*p)
            z[d]=fp.rn(z[d]+term)
        z[d]=fp.rn(z[d]+int(float(t.residual[x[-1],d]))*I)
    result=[]
    for j in range(t.t.v):
        value=0
        for d in range(2):
            u=int(float(t.raw["U"][d,j])*I)
            value=fp.rn(value+fp.rn(z[d]*u,I))
        result.append(value)
    m=max(x)
    high=next((j for j,b in enumerate(result) if b>result[m]),None)
    if high is not None:
        return -1-high
    equal=next((j for j,b in enumerate(result) if j!=m and b==result[m]),None)
    return 0 if equal is None else 1+equal


def custom(t):
    """Any single atom can always defer all directions, even if F4 suffices."""
    k,v=t.t.k,t.t.v
    result=[]
    totals=Counter()
    ids=[]
    for q in range(v):
        entries=[]
        for prefix in product(range(v),repeat=k-1):
            x=prefix+(q,)
            key,a,b=leaf_key(x)
            tag=literal(t,x)
            if tag:
                ids.append(int(np.ravel_multi_index(x,(v,)*k)))
            totals["ties" if tag>0 else "refuted" if tag<0 else "proved"]+=1
            jobs=((1<<v)-1)^(1<<max(x))
            entries.append((key,1<<a,1<<b,jobs,tag))
        # Reverse lexicographic geometry within each slice. Only the key order
        # is specified by the packet grammar.
        entries.sort(key=lambda p:(p[0],-p[1],-p[2]))
        result.append((np.array([r[:4] for r in entries],np.uint64),
                       np.array([r[-1] for r in entries],np.int16)))
    return result,totals,sorted(ids)


def decode_proof(t,raw,header):
    proof=packet.decode(raw,header)
    check(all(a.flags.aligned and b.flags.aligned and a.flags.c_contiguous and
              b.flags.c_contiguous for a,b in proof),"unaligned packet")
    data=packet.replay(t,proof)
    return data,packet.materialize(t,proof,data).tolist()


def validate(t,header,records,truth,expected):
    data,ids=decode_proof(t,packet.encode(header,records),header)
    check(ids==expected,"materialization")
    check(all(data[word]==truth[word] for word in ("proved","refuted","ties")),"misclassified box")


def rejected(t,header,records,note):
    blob=packet.encode(header,records)
    try:
        packet.replay(t,packet.decode(blob,header))
    except (ValueError,ArithmeticError):
        return
    raise ArithmeticError(("invalid packet accepted",note))


def mutation(t,header,rows,counter):
    for i in range(t.t.v):
        for j in range(len(rows[i][0])):
            table=[(a.copy(),b.copy()) for a,b in rows]
            labels=table[i][1]
            labels[j]=30000
            rejected(t,header,table,"wrong terminal verdict")
            counter["wrong_verdict"]+=1
            # The all-tie fixture has no certified forward directions.
            table=[(a.copy(),b.copy()) for a,b in rows]
            mask=int(table[i][0][j,3])
            table[i][0][j,3]=mask&(mask-1)
            rejected(t,header,table,"lost rival")
            counter["lost_rival"]+=1
        table=[(a.copy(),b.copy()) for a,b in rows]
        table[i]=table[i][0][1:],table[i][1][1:]
        rejected(t,header,table,"unproved omission")
        counter["omitted_cells"]+=1
        table=[(a.copy(),b.copy()) for a,b in rows]
        table[i]=table[i][0],table[i][1][1:]
        rejected(t,header,table,"claim count")
        counter["claim_count"]+=1


def raw_mutations(t,header,records,counter):
    base=packet.encode(header,records)
    for i in range(len(base)):
        for b in range(8):
            data=bytearray(base)
            data[i]^=1<<b
            try:
                checked=packet.replay(t,packet.decode(bytes(data),header))
            except (ValueError,ArithmeticError):
                counter["raw_rejected"]+=1
            else:
                check(checked["ties"]==t.t.v**t.t.k,"single bit changed truth")
                counter["equivalent_bit_changes"]+=1
    tagsize=int.from_bytes(base[:4],"little")
    z=4+tagsize
    for x in (base+b"X",base[:-1],base[:2],base[:z],base[:z]+struct.pack("<II",2**32-1,0)+base[z+8:],
              base[:z]+struct.pack("<II",0,1)+base[z+8:]):
        try:
            packet.decode(x,header)
        except (ValueError,ArithmeticError):
            counter["syntax_invalid"]+=1
        else:
            raise ArithmeticError("bad syntax")
    for field in header:
        try:
            packet.decode(base,{**header,field:"different"})
        except (ValueError,ArithmeticError):
            counter["scope_invalid"]+=1
        else:
            raise ArithmeticError("scope not pinned")


def run(lib):
    check(not lib.gate,"need non-gated fixtures")
    counter=Counter()
    stamp=sha256()
    for k,v,kind in product((3,4,5),(3,4),("tie","round","direction","mixed","variable")):
        model=small(lib,k,v,kind)
        orig,report=packet.producer(model)
        alter,truth,ids=custom(model)
        header=packet.meta(model,"operator-fixture")
        stamp.update(packet.encode(header,orig))
        validate(model,header,orig,truth,ids)
        validate(model,header,alter,truth,ids)
        counter["fixtures"]+=1
        counter["atoms"]+=v**k
        counter["replaced_by_singletons"]+=sum(len(a) for a,_ in alter)-sum(len(a) for a,_ in orig)
        counter["recursive_splits"]+=report.get("box_splits",0)
        for name in ("proved","refuted","ties"):
            counter[name]+=truth[name]
        if k==3 and v==3 and kind=="tie":
            mutation(model,header,alter,counter)
            raw_mutations(model,header,orig,counter)
        if k==5 and v==4 and kind=="variable":
            # Deliberately corrupt one of the recursively generated leaves.
            p=max(range(v),key=lambda q:len(orig[q][0]))
            table=[(a.copy(),b.copy()) for a,b in orig]
            table[p][0][1]=table[p][0][0]
            rejected(model,header,table,"duplicate leaf")
            counter["duplicate"]+=1
    return dict(counter,digest=stamp.hexdigest())


if __name__=="__main__":
    with e.build() as lib:
        print(run(lib))
