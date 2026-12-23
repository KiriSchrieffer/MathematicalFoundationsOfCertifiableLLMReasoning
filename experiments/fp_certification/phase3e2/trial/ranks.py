"""Same fixed S1 support, rank budgets and independently replayed bounds."""
from collections import Counter
from hashlib import sha256
from math import comb
from time import perf_counter
import numpy as np
from .config import put,read,gzput,gzread,require,wire,digest,parts
from ..scale import engine,certificate,choice,chosen,bench
from ...phase3c import arithmetic as fp


def measure(loader,dest):
    scale=dest/"rank"
    scheme=dest/"orders"
    scale.mkdir()
    scheme.mkdir()
    start=perf_counter()
    with engine.build() as lib:
        seal,curves,orders,flags=certificate.experiment(lib,loader,scale/"proof.gz")
        seal["build"]=lib.meta
    gzput(scale/"cuts.json.gz",curves)
    put(scale/"seal.json",seal)
    with choice.kernel() as lib:
        report=chosen.solve(lib,loader,scheme)
    put(scheme/"seal.json",report)
    require(all(report["header"][key]==seal["header"][key] for key in ("weights","source","shape")),
            "model identity")
    k,v,_=report["header"]["shape"]
    counts=report["results"]
    require(counts["natural_full"]==seal["natural"]["counts"]["joint"] and
            counts["natural_0"]==seal["natural"]["counts"]["coarse_joint"],"same rank support")
    # Natural order must agree pointwise prior to looking at any F0 result.
    for q in range(v):
        a=chosen.row(scheme,q,k,v)
        require(np.array_equal(a[:,0,0,2]>0,flags[0,q,:,0,0]>=3) and
                np.array_equal(a[:,1:,:-1,2]>0,flags[0,q,:,1:,1:]>=3),"natural rank mismatch")
    return dict(scale=digest(scale/"seal.json"),orders=digest(scheme/"seal.json"),
                curve=digest(scale/"cuts.json.gz"),elapsed=perf_counter()-start,
                actual=counts)


def budget(k,v):
    return [[comb(k-1,n)*(r**n-(r-1)**n) for r in range(1,v+1)] for n in range(k)]


def winners(items,q,k,v):
    price=budget(k,v)
    out=np.zeros((v,k),np.int8)
    for m in range(max(q,1),v):
        for n in range(1,k-int(q<m)):
            a=items[m,n,:m,2::2]
            if np.all(a[:,0,None]==a[:,1:]):continue
            mass=[sum(price[n][i] for i,t0 in enumerate(values) if t0) for values in a.T.tolist()]
            out[m,n]=mass.index(max(mass))
    return out


def labels(q,m,n,tokens,items,selected):
    if not n:return (int(items[m,0,0,2]),)*4
    scores=[]
    for j in (2,4,6):
        if j==2:pos=max(tokens)
        else:
            order=items[m,n,:m,j-1].tolist()
            pos=max(order.index(t) for t in tokens)
        scores.append(int(items[m,n,pos,j]))
    return (*scores,scores[int(selected[m,n])])


def draw(w,seed,scheme,flags,orders):
    k,v,d=len(w["P"]),len(w["E"]),len(w["O"])
    plan=dict(sample_pcg64=[20261222,429],random_count=256,flips_per_sign=32)
    samples=bench.sample_audit(w,seed,flags,orders,plan)
    visits=[[] for _ in range(v)]
    for data in samples["rows"]:visits[data[1][-1]].append(data)
    counts=Counter()
    for q in range(v):
        if not visits[q]:continue
        items=chosen.row(scheme,q,k,v)
        selected=winners(items,q,k,v)
        for data in visits[q]:
            group,x,natural,risk,rival,gap=data
            m=max(x)
            low=[t for t in x[:-1] if t<m]
            ls=labels(q,m,len(low),low,items,selected)
            require(ls[0]==int(natural>=3) and all(z in (0,1) for z in ls) and
                    (not any(ls) or gap>0),"sample claim invalid")
            if group=="uniform":
                for key,val in zip(("natural","chain","peel","adaptive"),ls,strict=True):
                    counts[key]+=val
            data.append(ls)
    samples["ordered"]=dict(counts)
    return samples


def exact(short,k,v,orders,flags,scheme,failed):
    require(k in (4,5) and v==64,"only short")
    basic=bench.ids_audit(flags,orders,failed)
    # Check all F0 failures and ties against every rank witness, including
    # the per-root order chosen on whole-domain criteria alone.
    total=Counter()
    winners_count=Counter()
    reverified=sha256()
    price=budget(k,v)
    methods=("natural","chain","peel","adaptive","mechanism")
    accepted=Counter()
    mixed=Counter()
    pure=Counter()
    word_status=Counter()
    hashed=sha256()
    for q in range(v):
        ids=failed[(failed&63)==q]
        coords=np.asarray([(ids>>(6*i))&63 for i in reversed(range(k))],dtype=np.int64)
        m=coords.max(axis=0)
        n=(coords[:-1]<m).sum(axis=0)
        item=chosen.row(scheme,q,k,v)
        hashed.update(item)
        sel=winners(item,q,k,v)
        # Validity and class-cardinality table. Rank zero represents n=0 only.
        masses=np.zeros((v,k,v),np.int64)
        for a in range(q,v):
            masses[a,0,0]=1
            if not a:continue
            for b in range(1,k-int(a!=q)):
                masses[a,b,1:a+1]=price[b][:a]
                winners_count[str(int(sel[a,b]))]+=1
        require(int(masses.sum())==v**(k-1),"eligibility")
        row_index=np.arange(v)[:,None,None]
        cols=np.arange(k)[None,:,None]
        rows=item[:,:,:,2::2]
        yes=np.zeros((3,v,k,v),np.bool_)
        yes[:,:,0,0]=rows[:,0,0].T==1
        yes[:,:,1:,1:]=rows[:,1:,:-1,:].transpose(3,0,1,2)==1
        groups=[yes[i] for i in range(3)]+[
            np.take_along_axis(yes,sel[None,:,:,None],axis=0)[0],
            flags[1,q]>=3]
        rank=np.zeros((v,k,v),np.int64)
        indices=np.arange(v,dtype=np.int64)
        for i,name in enumerate(methods):
            a=groups[i]
            if i==0:
                rank[:]=indices+1
                rank[indices,:,indices]=0
            elif i in (1,2):
                order=item[:,:,:,1+2*i]
                rank.fill(0)
                mi,ni,ri=np.nonzero(order>=0)
                rank[mi,ni,order[mi,ni,ri]]=ri+1
            elif i==3:
                rank.fill(0)
                for p0 in range(3):
                    which=sel==p0
                    if p0==0:
                        mi,ni=np.nonzero(which)
                        rank[mi,ni]=indices+1
                        rank[mi,ni,mi]=0
                    else:
                        order=item[:,:,:,1+2*p0]
                        mi,ni,ri=np.nonzero((order>=0)&which[...,None])
                        rank[mi,ni,order[mi,ni,ri]]=ri+1
            else:
                rank.fill(0)
                order=orders[1,q]
                mi,ri=np.nonzero(order>=0)
                rank[mi,:,order[mi,ri]]=(ri+1)[:,None]
                a=a.copy()
                a[:,1:,0]=False  # root aggregate is not a rank
            r=rank[m,n,coords[:-1]].max(axis=0)
            loc=(m*k+n)*v+r
            failures=np.bincount(loc,minlength=v*k*v).reshape(v,k,v)
            require(np.all(failures<=masses) and int(failures.sum())==len(ids) and
                    not np.any(a&(failures>0)),"rank false acceptance")
            trust=int(masses[a].sum())
            accepted[name]+=trust
            mixed[name]+=int((masses-failures)[failures>0].sum())
            pure[name]+=int(masses[(failures==0)&~a].sum())
            word_status[name]+=int((a&(masses>0)).sum())
            reverified.update(failures.tobytes())
        total["fail"]+=len(ids)
    require(hashed.hexdigest()==short["content"] and total["fail"]==len(failed),"sealed ranks")
    for name in methods:
        require(accepted[name]+mixed[name]+pure[name]==basic["strict"],"unexplained mass")
        if name!="mechanism":
            require(accepted[name]==short["results"][name+"_full"],"order mismatch")
    return dict(**basic,accepted=dict(accepted),mixed=dict(mixed),pure=dict(pure),
                accepting_groups=dict(word_status),failure_layout=reverified.hexdigest(),winners=dict(winners_count))


def audit(loader,seed,folder,seal,fail=None):
    a=perf_counter()
    w,source=loader()
    scale=folder/"rank"
    scheme=folder/"orders"
    require(digest(scale/"seal.json")==seal["scale"] and digest(scheme/"seal.json")==seal["orders"]
            and digest(scale/"cuts.json.gz")==seal["curve"],"rank ledger drift")
    info=read(scale/"seal.json")
    other=read(scheme/"seal.json")
    header,orders,flags=certificate.unpack((scale/"proof.gz").read_bytes(),certificate.metadata(w,source))
    require(header==info["header"] and digest(scale/"proof.gz")==info["bytes"]["digest"],"proof changed")
    k,v,d=header["shape"]
    sample=draw(w,seed,scheme,flags,orders)
    gzput(folder/"sample.json.gz",sample)
    check=dict(random=sample["counts"],rank_arms=sample["ordered"],samples=digest(folder/"sample.json.gz"))
    if fail is not None:
        check["full"]=exact(other,k,v,orders,flags,scheme,fail)
        require(check["full"]["accepted"]["mechanism"]==info["mechanism"]["counts"]["joint"],
                "risk census drift")
    else:
        sha=sha256()
        for q in range(v):sha.update(chosen.row(scheme,q,k,v))
        require(sha.hexdigest()==other["content"],"long order file drift")
    check["elapsed_s"]=perf_counter()-a
    return check
