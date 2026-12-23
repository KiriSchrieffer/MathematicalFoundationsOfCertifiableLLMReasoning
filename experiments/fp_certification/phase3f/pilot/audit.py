"""Post-generation check. Direct nonpositive IDs are used exclusively in this audit.

Short domains only. This script has no calls into the reverse-mask generator.
"""
from .base import (PANEL,csv_bytes,wire,archive,h,cohort,need,oldfile,OUT,BUDGETS,
                   mass,endpoints,SHAPES)
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from ...phase3e2.analysis.review_timing import evidence
import numpy as np
import sys,json,gzip,csv,io,psutil

DATA=OUT/"bracket"
REPORT=OUT/"short_audit"


def negative_labels(ids,k):
    """Recover root cardinalities and low alphabets. 63 can safely pad a missing low."""
    widths=defaultdict(set)
    blocked=Counter()
    signature=defaultdict(set)
    for i in range(0,len(ids),200000):
        part=ids[i:i+200000].astype(np.int64)
        z=np.asarray([(part>>r)&63 for r in range(0,6*k,6)])
        m=z.max(axis=0)
        n=(z[1:]<m).sum(axis=0)
        key=(z[0]*64+m)*k+n
        keys,num=np.unique(key,return_counts=True)
        blocked.update(dict(zip(keys.tolist(),num.tolist())))
        small=z[1:].min(axis=0)
        big=np.where(z[1:]<m,z[1:],-1).max(axis=0)
        ok=(n>0)&np.all((z[1:]==m)|(z[1:]==small)|(z[1:]==big),axis=0)
        packed=np.unique((key[ok]*64+small[ok])*64+big[ok])
        for item in packed.tolist():
            u,y=divmod(item,64)
            root,x=divmod(u,64)
            signature[root].add((x,y))
        # Keep distinct low-alphabet masks only up to the sparse limit (sum of lengths <= m).
        # Encoding sorted tokens as base-64 digits after replacing repeated or high positions.
        tokens=np.sort(z[1:],axis=0)
        repeated=np.zeros_like(tokens,dtype=bool)
        repeated[1:]=tokens[1:]==tokens[:-1]
        tokens[(tokens==m)|repeated]=63
        tokens.sort(axis=0)
        code=key.copy()
        for row in tokens:code=code*64+row
        scale=64**(k-1)
        for item in np.unique(code[n>=2]).tolist():
            root,digits=divmod(item,scale)
            if len(widths[root])>63:continue
            bits=0
            for _ in range(k-1):
                digits,t=divmod(digits,64)
                if t<63:bits|=1<<t
            need(bits>0,"empty signature")
            widths[root].add(bits)
    return blocked,signature,widths


def measure(items,k,m,n):
    row=items[m,n,:m]
    wt=mass(k,n,64)
    # Rebuild deployed full counts from each of the original three signed vectors.
    jumps=[wt[j]-wt[j-1] for j in range(1,m+1)]
    v=max(sum(a*b for a,b in zip(jumps,row[:,offset].tolist(),strict=True)) for offset in (2,4,6))
    return v


def one(e,main):
    seed=e["seed"]
    k=int(e["shape"].split("-")[0])
    p=PANEL/"proof"/e["shape"]/str(seed)
    probe=json.loads((DATA/"models"/f"{seed}.json").read_bytes())
    raw=gzip.decompress((DATA/"short"/f"{seed}.gz").read_bytes())
    need(h(raw)==probe["outer_mask"],"research masks")
    tags=np.frombuffer(raw,dtype="<u8").reshape(64,64,k,65)
    audit=json.loads(oldfile(p/"audit.json"))
    need(audit["weights"]==probe["weights"]==main["weights"] and audit["entry"]==e,"identity")
    ids,tie=evidence.member_ids(p,k,audit)
    need(len(ids)==int(main["failed"]) and len(tie)==int(main["target_ties"]),"truth")
    bad,sig,widths=negative_labels(ids,k)
    f=Counter()
    N=64**k
    for b in BUDGETS:
        f["true_upper_"+b]=N
        f["true_upper_knownmass_"+b]=N
    events=set()
    x=tags[:,:, :,64]
    for i in np.flatnonzero(x).tolist():
        need(i in bad,"negative coarse witness missing from exact labels")
        events.add(i)
    need(int(x.sum())==len(events) and len(events)==probe["upper_planes"]+probe["n0_unary"],"coarse exclusion")
    for name in ("true_witnesses","true_pure","true_cross","reverse_pure","reverse_cross","full_not_universal",
                "nontrivial_not_universal","labels_checked","missing_coarse","n0_missing","actual_pure_not_in_inner"):
        f[name]=0
    streams={}
    for index,z in sorted(bad.items()):
        y,n=divmod(index,k)
        q,m=divmod(y,64)
        need(m>=q and 0<=n<k-int(m!=q),"root")
        if index not in events:f["missing_coarse"]+=1
        if n==0:
            need(z==1,"singleton n=0")
            f["n0_missing"]+=1-int(x[q,m,n])
            for b in BUDGETS:
                f["true_upper_"+b]-=1
                f["true_upper_knownmass_"+b]-=1
            continue
        W=mass(k,n,64)
        vol=W[m]
        if n>=2:
            edges=widths[index]
            cost=sum(z0.bit_count() for z0 in edges)
            found=0
            for support in edges:found|=support
            for label,allowed in [("affected",True),("sparse",n*len(edges)<=m),
                 ("profile",cost<=m),("disjoint",found.bit_count()==cost),("full_size",cost==len(edges)*n and found.bit_count()==cost)]:
                f[label+"_roots"]+=int(allowed)
                f[label+"_mass"]+=vol*int(allowed)
                f[label+"_failures"]+=z*int(allowed)
        t=sig.get(index,set())
        B={a for a in range(m) if (a,a) in t}
        pairs=defaultdict(set)
        for a,b in t:
            if a!=b:
                pairs[a].add(b)
                pairs[b].add(a)
        rawmask=tags[q,m,n,:m].tolist()
        neg={i for i,a in enumerate(rawmask) if a==1<<i}
        need(neg<=B,"invalid singleton blocker")
        for a,z0 in enumerate(rawmask):
            if a not in neg:
                want=sum(1<<b for b in pairs[a].intersection(neg))
                need(z0&~want==0,"invalid two-symbol blocker")
                f["reverse_cross"]+=z0.bit_count()
        f["reverse_pure"]+=len(neg)
        d=sorted(len(B-pairs[a]) for a in range(m) if a not in B)
        u=[i+1+n0 for i,n0 in enumerate(d)]
        U=endpoints(u,m,W)
        U[0]=0
        for tag,score in zip(BUDGETS,U,strict=True):
            f["true_upper_"+tag]-=vol-score
            f["true_upper_knownmass_"+tag]-=vol-min(score,vol-z)
        f["true_pure"]+=len(B)
        f["true_cross"]+=(m-len(B))*len(B)-sum(d)
        if q not in streams:
            buf=gzip.decompress(oldfile(p/"orders"/f"q{q}.gz"))
            streams.clear()
            streams[q]=np.frombuffer(buf,"<i2").reshape((64,k,64,7))
        cand=streams[q]
        a=measure(cand,k,m,n)
        support=int((cand[m,n,:m,0]>=0).sum())
        need(a<=min(vol-z,U[-1]) and support<=m-len(B),"semantic contradiction")
        f["full_not_universal"]+=int(a<U[-1])
        f["nontrivial_not_universal"]+=int(a<U[-1] and n>=2 and 0<support<m)
        f["actual_pure_not_in_inner"]+=m-len(B)-support
        f["labels_checked"]+=1
    # Roots with no true failures have capacity equal to their entire mass.
    # Missing positive cells there are detected from occupancy and the positive-mask table.
    none=0
    for q in range(64):
        buf=gzip.decompress(oldfile(p/"orders"/f"q{q}.gz"))
        row=np.frombuffer(buf,"<i2").reshape((64,k,64,7))
        for m in range(q,64):
            root=(q*64+m)*k
            if root not in bad:none+=int(row[m,0,0,2]==0)
            for n in range(1,k-int(m!=q)) if m else ():
                if root+n in bad:continue
                c=row[m,n,:m]
                if np.any(c[:,2]): # all-positive natural order is sufficient for the fast path
                    if (c[:,2]==1).all():continue
                fitted=int((c[:,0]>=0).sum())
                accepted=any(all(c[:,z].tolist()) for z in (2,4,6))
                f["actual_pure_not_in_inner"]+=m-fitted
                f["full_not_universal"]+=int(not accepted)
                f["nontrivial_not_universal"]+=int(not accepted and n>=2 and 0<fitted<m)
    f["n0_positive_miss"]=none
    f["true_witnesses"]=f["true_pure"]+f["true_cross"]
    need(f["reverse_pure"]==probe["upper_bad_pure"] and f["reverse_cross"]==probe["upper_bad_cross"],"recorded masks")
    f["universal_count"]=probe["roots"]-f["full_not_universal"]
    f["universal_exposed"]=probe["exposed"]-f["nontrivial_not_universal"]
    need(probe["roots_yes"]<=f["universal_count"]<=probe["original_tight"] and
         probe["exposed_yes"]<=f["universal_exposed"]<=probe["exposed"]-probe["exposed_no"],"universal status")
    for tag in BUDGETS:
        need(probe["primal_"+tag]<=probe["inner_upper_"+tag]<=f["true_upper_"+tag]
             <=probe["outer_upper_"+tag] and probe["primal_"+tag]<=f["true_upper_knownmass_"+tag],"ceiling order")
    P=N-len(ids)
    actual=probe["primal_full"]
    pure=int(main["pure_adaptive"])
    mixed=int(main["mixed_adaptive"])
    need(P==actual+pure+mixed and actual+pure<=f["true_upper_knownmass_full"],"loss identity")
    f["strict"]=P
    f["misses"]=P-actual
    f["mixed"]=mixed
    f["pure"]=pure
    f["min_geometry_by_reverse"]=max(0,P-probe["outer_upper_full"])
    f["min_geometry_by_reference"]=P-f["true_upper_knownmass_full"]
    f["max_geometry_by_reference"]=mixed
    f["max_search"]=probe["inner_upper_full"]-actual
    f["min_arithmetic"]=max(0,actual+pure-probe["inner_upper_full"])
    f["max_arithmetic"]=f["true_upper_knownmass_full"]-actual
    return dict(shape=e["shape"],seed=seed,weights=main["weights"],nonpositive=len(ids),ties=len(tie),
                labels_sha=h(ids),**dict(f))


def audit_chunk(group,i):
    cpus=psutil.Process().cpu_affinity()
    psutil.Process().cpu_affinity([cpus[(i*3)%len(cpus)]])
    lookup={int(r["seed"]):r for name,n in SHAPES[:2] for r in csv.DictReader(
        io.StringIO(oldfile(PANEL/"report"/(name+".csv")).decode("utf-8-sig")))}
    return [one(x,lookup[x["seed"]]) for x in group]


def main(save):
    cases=[e for e in cohort() if e["shape"] in ("4-64","5-64")]
    for e in cases:need((DATA/"models"/f"{e['seed']}.json").is_file(),"generate first")
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(audit_chunk,cases[i::4],i) for i in range(4)]
        rows=sorted([r for x in jobs for r in x.result()],key=lambda d:d["seed"])
    result={}
    for name,size in SHAPES[:2]:
        d=[x for x in rows if x["shape"]==name]
        need(size==len(d),"audit roster")
        result[name]={k:sum(r.get(k,0) for r in d) for k in sorted({k for r in d for k,y in r.items() if type(y) is int and k!="seed"})}
    archive(REPORT/"models.csv",csv_bytes(rows),save)
    archive(REPORT/"summary.json",wire(result),save)
    for name,r in result.items():print(name,r["misses"],r["min_geometry_by_reverse"],r["min_geometry_by_reference"])


if __name__=="__main__":main("--save" in sys.argv)
