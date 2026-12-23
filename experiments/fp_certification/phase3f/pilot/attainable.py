"""Post-hoc audit of individual versus simultaneous attainability, for K=4,5 only.

The only labels are from the sealed Phase 3E.2 short-domain reference, read after
all lower and upper archives have been produced. This code proposes no order.
"""
from contextlib import contextmanager
from collections import Counter
from itertools import permutations
from math import comb
from pathlib import Path
from statistics import mean
from random import Random
import csv,ctypes as ct,gzip,json,os,shutil,subprocess,sys,tempfile

import psutil
from .base import (OUT,HERE,SHAPES,PANEL,archive,cohort,csv_bytes,need,oldfile,
                   h,wire,np)
from ...phase3e2.analysis.review_timing import evidence


@contextmanager
def engine():
    with tempfile.TemporaryDirectory() as tmp:
        win=os.name=="nt"
        dst=Path(tmp)/("attain.dll" if win else "attain.so")
        subprocess.run([shutil.which("g++"),"-std=c++17","-Wall","-Wextra","-O3","-shared",
                        "-static" if win else "-fPIC",str(HERE/"attainable.cpp"),"-o",str(dst)],check=True)
        lib=ct.CDLL(str(dst))
        raw=np.ctypeslib.ndpointer(dtype=np.uint64,ndim=1,flags="C_CONTIGUOUS")
        lib.induced.argtypes=[ct.c_int]*3+[raw]*4
        lib.induced.restype=ct.c_int
        def compute(m,n,obstacles,counts,negative):
            out=np.empty(20,np.uint64)
            need(len(negative)==m and len(obstacles)==len(counts),"buffer size")
            res=lib.induced(m,n,len(counts),obstacles,counts,negative,out)
            need(res==0,("induced",res,m,n))
            return out.reshape((5,4)).tolist()
        try:yield compute
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def challenge(solve):
    # Only for the independent check. Enumerate actual permutation words, no
    # calls to the isolated-point test in the expectation for a=1,2.
    rng=Random(208128)
    records=Counter()
    for m,n in [(1,1),(2,1),(2,2),(3,2),(3,3),(4,2),(4,4),(5,4),(6,4)]:
        supports=[z for z in range(1,1<<m) if z.bit_count()<=n]
        perms=[]
        for order in permutations(range(m)):
            masks=[sum(1<<i for i,s in enumerate(supports)
                       if next(t for t in reversed(order) if (s>>t)&1)==a) for a in order]
            for word in range(1<<m):
                fee=((word^(word>>1))&((1<<(m-1))-1)).bit_count()
                if fee<=2:perms.append((sum(x for i,x in enumerate(masks) if word>>i&1),fee))
        perms=list(set(perms))
        families=(range(1<<len(supports)) if len(supports)<=10 else
                  [0,(1<<len(supports))-1]+[rng.getrandbits(len(supports)) for _ in range(150)])
        for word in families:
            bad={s for i,s in enumerate(supports) if word>>i&1}
            singles=sum(s for s in bad if s.bit_count()==1)
            masks=[]
            for a in range(m):
                if singles>>a&1:masks.append(1<<a)
                else:masks.append(sum(1<<b for b in range(m) if (singles>>b&1)
                                      and (1<<a|1<<b) in bad))
            scan=solve(m,n,np.array(sorted(bad),np.uint64),np.ones(len(bad),np.uint64),
                       np.array(masks,np.uint64))
            direct=[[0]*4 for _ in range(5)]
            accept1=accept2=0
            for witness,fee in perms:
                if witness&word:continue
                if fee<=1:accept1|=witness
                accept2|=witness
            # A second, explicit union closure independent of the subset transform.
            closure={0}
            for edge in bad:
                closure.update({s|edge for s in closure if (s|edge).bit_count()<=n})
            for i,s in enumerate(supports):
                j=s.bit_count()-1
                have=all((s&masks[t])!=0 for t in range(m) if s>>t&1)
                direct[0][j]+=int(s in bad)
                direct[1][j]+=int(not (accept2>>i&1))
                direct[2][j]+=int(not (accept1>>i&1))
                direct[3][j]+=int(have)
                direct[4][j]+=int(have and s in bad)
                need((s in closure)==(not (accept2>>i&1)),"union closure")
                records["signatures"]+=1
            need(direct==scan,("support access",m,n,word,direct,scan))
            records["families"]+=1
    return dict(records)


def split_ids(ids,k):
    # Base-64 query is the last digit, excluded from the set of low symbols.
    # Compress negatives by (query, maximum, number of low prefix tokens, support).
    bank={}
    for start in range(0,len(ids),250000):
        u=ids[start:start+250000].astype(np.uint64)
        q=u%64
        seq=[]
        high=q.copy()
        for _ in range(k-1):
            u=u//64
            seq.append(u%64)
            high=np.maximum(high,seq[-1])
        cnt=np.zeros(len(q),np.uint64)
        sup=cnt.copy()
        for t in seq:
            cnt+=t<high
            sup|=(t<high).astype(np.uint64)<<t
        root=(q*64+high)*k+cnt
        order=np.argsort(root)
        val=root[order]
        sup=sup[order]
        ends=np.r_[0,np.where(val[:-1]!=val[1:])[0]+1,len(q)]
        for a,b in zip(ends,ends[1:]):
            bank.setdefault(int(val[a]),[]).append(sup[a:b])
    for key,blocks in sorted(bank.items()):
        q_m,n=divmod(key,k)
        q,m=divmod(q_m,64)
        types,freq=np.unique(np.concatenate(blocks),return_counts=True)
        yield q,m,n,types,freq.astype(np.uint64)


def exact_cap(m,n,bad,mult):
    # From the COMPLETE, post-seal list of blocked supports. Valid only for diagnostics.
    B=[a for a in range(m) if 1<<a in bad]
    free=[a for a in range(m) if 1<<a not in bad]
    weights=[m-i-s for i,s in enumerate(sorted(sum((1<<a|1<<b) in bad for b in B)
                                                  for a in free))]
    need(all(1<=r<=m for r in weights) and len(set(weights))==len(free),"upper positions")
    return mult*sum(r**n-(r-1)**n for r in weights)


def analyze(e,reference,solve):
    shape,seed=e["shape"],e["seed"]
    k=int(shape.split("-")[0])
    p=PANEL/"proof"/shape/str(seed)
    plan=json.loads((OUT/"bracket"/"models"/f"{seed}.json").read_bytes())
    audit=json.loads(oldfile(p/"audit.json"))
    need(audit["entry"]==e and audit["weights"]==plan["weights"]==reference["weights"],"case")
    ids,ties=evidence.member_ids(p,k,audit)
    need(h(ids)==reference["labels_sha"] and len(ties)==int(reference["ties"]),"membership")
    raw=gzip.decompress((OUT/"bracket"/"short"/f"{seed}.gz").read_bytes())
    need(h(raw)==plan["outer_mask"],"mask")
    masks=np.frombuffer(raw,"<u8").reshape(64,64,k,65)
    totals=Counter(dict(negatives=0,roots=0,nonnegative_unseen=0,same_support=0,
                        individual=0,one_cut_individual=0,signed_individual=0,
                        joint_lower=0,rank_loss=0,rank_loss_clipped=0,upper_improved_roots=0))
    for q,m,n,types,freq in split_ids(ids,k):
        w=int(freq.sum())
        totals["negatives"]+=w
        totals["roots"]+=1
        if not n:
            need(w==1 and list(types)==[0],"n0")
            totals["rank_loss"]+=1
            totals["rank_loss_clipped"]+=1
            continue
        need(1<=m<=63 and q<=m and n<k-int(q!=m),"bad root")
        negative=masks[q,m,n,:m]
        marks,inaccessible,one,signed,signed_neg=solve(m,n,types,freq,negative)
        mult=comb(k-1,n)
        size=mult*m**n
        # Number of onto maps by inclusion-exclusion. Common low positions chosen separately.
        weight=[mult*sum((-1)**(j-i)*comb(j,i)*i**n for i in range(1,j+1)) for j in range(1,5)]
        def volume(counts):return sum(a*b for a,b in zip(counts,weight,strict=True))
        count=volume(inaccessible)
        ident=volume(signed)-sum(signed_neg)
        need(len(types)==sum(marks) and w<=volume(marks)<=count<=volume(one)<=size
             and 0<=ident<=count-w,"pointwise hierarchy")
        upper=exact_cap(m,n,set(types.tolist()),mult)
        joint=max(0,size-count-upper)
        totals["same_support"]+=volume(marks)-w
        totals["individual"]+=count-w
        totals["one_cut_individual"]+=volume(one)-w
        totals["signed_individual"]+=ident
        totals["joint_lower"]+=joint
        totals["upper_improved_roots"]+=int(size-count<min(upper,size-w))
        totals["rank_loss"]+=size-upper
        totals["rank_loss_clipped"]+=max(w,size-upper)
        totals["nonnegative_unseen"]+=int(not masks[q,m,n,64])
    T=64**k-len(ids)
    M=T-plan["primal_full"]
    I=totals["individual"]
    J=totals["joint_lower"]
    U=int(reference["mixed"])
    need(totals["negatives"]==len(ids) and T==int(reference["strict"]) and
         64**k-totals["rank_loss"]==int(reference["true_upper_full"]) and
         64**k-totals["rank_loss_clipped"]==int(reference["true_upper_knownmass_full"]),"truth caps")
    need(0<=I<=I+J<=U<=M and I+J>=int(reference["min_geometry_by_reference"]),"decomposition")
    return dict(seed=seed,shape=shape,weights=plan["weights"],strict=T,misses=M,**totals,
                one_to_two=totals["one_cut_individual"]-I,individually_attainable=T-I,
                joint_upper=U-I,reachable_misses=M-I,individual_share=I/M if M else None)


def run(save):
    psutil.Process().cpu_affinity([psutil.Process().cpu_affinity()[-1]])
    with (OUT/"short_audit"/"models.csv").open(encoding="utf8") as f:
        ref={int(r["seed"]):r for r in csv.DictReader(f)}
    cases=[e for e in cohort() if e["seed"] in ref]
    need(len(cases)==len(ref)==128,"roster")
    with engine() as solve:
        tests=challenge(solve)
        print(tests,flush=True)
        rows=[analyze(e,ref[e["seed"]],solve) for e in cases]
    report={}
    for name,total in SHAPES[:2]:
        members=[r for r in rows if r["shape"]==name]
        need(len(members)==total and all(r["misses"] for r in members),"panel")
        d={key:sum(r[key] for r in members) for key in members[0] if
           isinstance(members[0][key],int) and key!="seed"}
        d["individual_mean_share"]=mean(r["individual_share"] for r in members)
        d["individual_min_share"]=min(r["individual_share"] for r in members)
        d["individual_pooled_share"]=d["individual"]/d["misses"]
        d["n"]=total
        report[name]=d
    archive(OUT/"attainable"/"summary.json",wire(dict(tests=tests,panels=report)),save)
    archive(OUT/"attainable"/"models.csv",csv_bytes(rows),save)
    print(report)


if __name__=="__main__":run("--save" in sys.argv)
