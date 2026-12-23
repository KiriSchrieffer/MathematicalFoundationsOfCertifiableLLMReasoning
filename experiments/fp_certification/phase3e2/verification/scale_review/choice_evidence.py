"""Read and compare the old scale flags. Map all Q4/Q5 strict failures to ranks."""
from collections import Counter,defaultdict
from io import BytesIO
from hashlib import sha256
import json
import gzip
import numpy as np
from .choice_replay import SCALE,ROOT,read,require,signature
from .choice_positions import shift
from ...diagnostics.frozen import archive_index,load,RELEASE
from ...exhaustive.binding import verified_ids
from ....phase3c.checker import GRAPH


def reference(shape,seed,header):
    path=SCALE/shape/str(seed)
    status=json.loads(read(path/"status.json"))
    require(status["status"]=="passed" and status["exit"]==0,"SCALE incomplete")
    report=json.loads(read(path/"audit.json",status["audit"]))
    files=report["digests"]
    payload=gzip.decompress(read(path/"certificate.gz",files["certificate.gz"]))
    n=int.from_bytes(payload[:4],"little")
    meta=json.loads(payload[4:4+n])
    require(meta==report["header"],"SCALE certificate header")
    for attr in ("shape","graph","weights","source"):
        require(header[attr]==meta[attr],"inconsistent old model "+attr)
    k,v,d=header["shape"]
    require(len(payload)==4+n+2*(2+k)*v**3,"SCALE packet length")
    orders=np.frombuffer(payload,"<i2",2*v**3,4+n).reshape(2,v,v,v)
    flags=np.frombuffer(payload,"u1",offset=4+n+4*v**3).reshape(2,v,v,k,v)
    rows=defaultdict(list)
    for group,x,_,_,winner,gap in json.loads(read(path/"samples.json",files["samples.json"]))["rows"]:
        rows[x[-1]].append((x,gap))
    return report,orders[0],flags[0],rows


def ids_for(shape,seed,w,repeat):
    if shape=="4-64":
        index=archive_index()
        folder="results/official/"+str(seed)+"/"
        verdict=json.loads(load(folder+"truth.json",index))
        ids=np.load(BytesIO(load(folder+"fail.npy",index)),allow_pickle=False)
        require(verdict["graph"]==GRAPH and verdict["weight_sha256"]==signature(w),
                "strict oracle mismatch")
        require(verdict["failed"]==len(ids) and verdict["strict"]+len(ids)==64**4 and
                ids.dtype.str=="<u4" and ids.ndim==1 and np.all(ids[:-1]<ids[1:]) and
                np.all(ids<64**4),"4-64 F0 evidence")
    elif shape=="5-64":
        ids=verified_ids(w,seed,repeat=repeat)
    else:
        return {},0,None
    # Batches by query, maximum and number of low positions.
    k=int(shape.split("-")[0])
    buckets=defaultdict(list)
    for start in range(0,len(ids),250000):
        raw=ids[start:start+250000]
        x=np.stack([(raw>>(6*i))&63 for i in reversed(range(k))],axis=1).astype(np.int16)
        back=(x.astype(np.int64)*np.array([64**i for i in reversed(range(k))])).sum(1)
        require(np.array_equal(back,raw),"ID order")
        q=x[:,-1]
        m=x.max(axis=1)
        n=(x[:,:-1]<m[:,None]).sum(1)
        key=(q*64+m)*k+n
        order=np.argsort(key,kind="stable")
        ks=key[order]
        first=np.flatnonzero(np.r_[True,ks[1:]!=ks[:-1]])
        for a,b in zip(first,np.r_[first[1:],len(ks)],strict=True):
            i=order[a]
            buckets[int(q[i]),int(m[i]),int(n[i])].append(x[order[a:b],:-1])
    data={p:np.concatenate(values) for p,values in buckets.items()}
    require(len(ids)==sum(map(len,data.values())),"ID batch size")
    return data,len(ids),sha256(ids).hexdigest()


def sampled(q,rows,items):
    checks=positive=0
    for x,margin in rows[q]:
        m=max(x)
        low=[t for t in x[:-1] if t<m]
        n=len(low)
        for col in (2,4,6):
            if not n:r=0
            elif col==2:r=max(low)
            else:
                order=items[m,n,:m,col-1].tolist()
                r=max(order.index(t) for t in low)
            status=int(items[m,n,r,col])
            require(status in (0,1) and (not status or margin>0),"stored sample false positive")
            checks+=1
            positive+=status
    return checks,positive


def strict_check(m,n,inputs,orders,pos,targets,zero=False):
    total=len(inputs)
    if not n:
        require(not zero,"false zero-count certificate")
        return total
    for order,p,selected in zip(orders,pos,targets,strict=True):
        # Independently compute latest rank under both the original and moved orders.
        prior=None
        for t in (p,*selected[:3]):
            if not t:continue
            if t==prior:continue
            prior=t
            if t==p:permutation=order
            else:
                rel=shift(m,p,t)
                permutation=[order[x] for x in rel]
            rank=np.zeros(m+1,dtype=np.int16)
            rank[permutation]=np.arange(1,m+1)
            # Prefix equal to m has rank 0 by construction and never dominates a low token.
            latest=rank[inputs].max(1)
            passed=np.zeros(m+1,dtype=np.bool_)
            passed[list(t)]=True
            require(not np.any(passed[latest]),"strict F0 accepted")
    return total
