"""Rank bytes, rank-weight tables and grouped physical memberships."""
from source import require,wire,digest,json,gzip,Counter,sha256,BytesIO
from collections import defaultdict
from functools import lru_cache
from math import comb
import numpy as np

BASE=("natural","mechanism")
CHOICES=("natural","chain","peel")
METHODS=(*CHOICES,"adaptive","mechanism")
PRICES=("0","1","2","full")


@lru_cache(None)
def widths(m,k,n):
    c=comb(k-1,n)
    return tuple(c*((i+1)**n-i**n) for i in range(m)) if n else (1,)


def unpack(e):
    packed=e.get("rank/proof.gz")
    meta=e.rank["bytes"]
    require(meta["digest"]==digest(packed) and meta["compressed"]==len(packed),"scale archive")
    k,v=e.k,e.v
    raw=gzip.decompress(packed)
    n=int.from_bytes(raw[:4],"little")
    require(4+n+2*(2+k)*v**3==len(raw)==meta["raw"] and
            raw[4:4+n]==wire(e.rank["header"]),"scale wire format")
    order=np.frombuffer(raw,"<i2",count=2*v**3,offset=4+n).reshape(2,v,v,v)
    flags=np.frombuffer(raw,"u1",offset=4+n+4*v**3).reshape(2,v,v,k,v)
    return order,flags


def stream(e):
    first=e.get("orders/claimed.json")
    doc=json.loads(first)
    require(doc["header"]==e.order["header"] and doc["data"]==e.order["content"] and
            doc["counts"]==e.order["query"] and doc["header"]["format"]=="int16-le-m,n,r,7",
            "choice claim")
    k,v=e.k,e.v
    sha=sha256()
    plain=stored=len(first)
    for q in range(v):
        packet=e.get("orders/q"+str(q)+".gz")
        raw=gzip.decompress(packet)
        require(len(raw)==v*k*v*14,"rank item length")
        sha.update(raw)
        stored+=len(packet)
        plain+=len(raw)
        yield q,np.frombuffer(raw,"<i2").reshape(v,k,v,7)
    require(sha.hexdigest()==e.order["content"] and stored==e.order["bytes_archive"]
            and plain==e.order["raw_size"],"choice packet digest or byte count")


def nonpositive(e):
    if e.k not in (4,5):
        return {},None
    tr=json.loads(e.get("truth.json"))
    stats=e.audit["truth"]
    if e.k==4:
        data=e.get("fail.npy")
        require(tr["fail_sha256"]==digest(data) and tr["weight_sha256"]==e.identity
                and tr["total"]==e.domain,"Q4 F0 binding")
    else:
        packed=e.get("failed.npy.gz")
        rec=tr["archive"]
        require(digest(packed)==rec["sha256"] and len(packed)==rec["bytes"] and
                tr["weights"]==e.identity and tr["domain"]==e.domain,"Q5 F0 binding")
        data=gzip.decompress(packed)
    buf=BytesIO(data)
    ids=np.load(buf,allow_pickle=False)
    require(not buf.read(1) and ids.ndim==1 and ids.dtype.str=="<u4" and
            len(ids)==stats["failed"]==tr["failed"] and
            e.domain-len(ids)==tr["strict"]==stats["strict"] and
            np.all(ids[1:]>ids[:-1]) and np.all(ids<e.domain),"strict failure universe")
    if e.k==5:require(sha256(ids).hexdigest()==rec["raw"],"Q5 raw digest")
    require(stats["strict"]+stats["wrong"]+stats["target_ties"]==e.domain,
            "target tie or strict accounting")
    parts=defaultdict(list)
    for pos in range(0,len(ids),200000):
        z=ids[pos:pos+200000]
        seq=np.column_stack([(z>>(6*j))&63 for j in reversed(range(e.k))]).astype(np.int16)
        restore=np.zeros(len(z),np.int64)
        for j in range(e.k):restore=64*restore+seq[:,j]
        require(np.array_equal(restore,z),"C-order mapping")
        m=seq.max(1)
        n=(seq[:,:-1]<m[:,None]).sum(1)
        tag=(seq[:,-1]*64+m)*e.k+n
        perm=np.argsort(tag,kind="stable")
        tags=tag[perm]
        offsets=np.flatnonzero(np.r_[True,tags[1:]!=tags[:-1]])
        for left,right in zip(offsets,np.r_[offsets[1:],len(perm)],strict=True):
            i=perm[left]
            key=(int(seq[i,-1]),int(m[i]),int(n[i]))
            parts[key].append(seq[perm[left:right],:-1])
    groups={k:np.concatenate(v) for k,v in parts.items()}
    require(sum(len(v) for v in groups.values())==len(ids),"ID grouping")
    return groups,dict(domain=e.domain,strict=stats["strict"],failed=len(ids),
            wrong=stats["wrong"],ties=stats["target_ties"],digest=sha256(ids).hexdigest())


def rank_hits(seq,order,positions,m,n):
    """Return the precise set of rank indices touched by a nonpositive input."""
    if not n:
        require(not positions,"zero-rank false acceptance")
        return (0,)
    inv=np.zeros(m+1,np.int16)
    inv[order]=np.arange(1,m+1)
    groups=np.unique(inv[seq].max(axis=1))
    require(groups[0]>=1 and not set(groups).intersection(positions),"false rank acceptance")
    return tuple(int(r)-1 for r in groups)
