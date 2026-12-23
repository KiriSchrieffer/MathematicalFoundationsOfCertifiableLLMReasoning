"""Reconstruct both complete signed supports on the short residuals from weights.

Only the pre-existing weight, accepted-order, and no-label interval archives
determine the roots. Never import the reference scanner or terminal audit here.
"""
from .base import (load,oldfile,build,cohort,OUT,need,archive,h,wire,sc,np)
from itertools import combinations
from math import comb
from hashlib import sha256
from collections import Counter
import gzip,sys,psutil,json

DEST=OUT/"supports"
Q=1<<44


def terms(t,z,q,m,back):
    # Independent scalar integer path for the local bounds, then a batched word sum.
    a,b,c,e=t.parts[:4]
    k,v=t.k,t.v
    values=np.zeros((k,v,v-1),np.int64)
    for i in range(k):
        exponent=k-1 if i<2 else k-i
        coeff=[Q*((1<<24)-1)**exponent//(1<<(24*exponent)),
               -(-Q*((1<<24)+1)**exponent//(1<<(24*exponent)))]
        for j in range(v):
            if j==m:continue
            y,o=(j,m) if back else (m,j)
            d=int(a[q,y,o])-int(c[q,y,o])
            base=min(d*coeff[0],d*coeff[1])//Q
            for token in ([q] if i==k-1 else range(m+1)):
                u=base+int(b[y,i,token,o])-int(e[y,i,token,o])
                w=z[m,i,token]
                x=min(u*int(w[0]),u*int(w[1]))//Q
                need(abs(x)<(1<<62)//k,"signed sum overflow")
                values[i,token,j-int(j>m)]=x
    return values


def scan(t,q,m,n,forward,reverse,undecided=None):
    k=t.k
    digest=sha256()
    obstacles=set()
    known=set()
    labels=[0,0,0]
    for positions in combinations(range(k-1),n):
        for start in range(0,m**n,4096):
            ixs=np.arange(start,min(start+4096,m**n))
            seq=np.full((k,len(ixs)),m,dtype=np.uint8)
            seq[-1]=q
            low=np.zeros(len(ixs),np.uint64)
            for i in reversed(positions):
                sym=ixs%m
                low|=np.uint64(1)<<sym.astype(np.uint64)
                seq[i]=sym
                ixs=ixs//m
            def score(T):
                total=T[0,seq[0]].copy()
                for i in range(1,k):total+=T[i,seq[i]]
                return total
            ok=score(forward).min(axis=1)>=16
            no=score(reverse).max(axis=1)>=16
            need(not (ok&no).any(),"conflicting signs")
            labels[0]+=int(ok.sum())
            labels[1]+=int(no.sum())
            labels[2]+=int((~(ok|no)).sum())
            if undecided is not None:
                for j in np.flatnonzero(~(ok|no)).tolist():
                    undecided.setdefault(int(low[j]),[]).append(tuple(seq[:,j].tolist()))
            obstacles.update(np.unique(low[~ok]).tolist())
            known.update(np.unique(low[no]).tolist())
            digest.update(seq.T.tobytes())
            digest.update((ok.astype(np.uint8)+2*no.astype(np.uint8)).tobytes())
    need(sum(labels)==comb(k-1,n)*m**n and known<=obstacles,"whole root")
    return sorted(obstacles),sorted(known),labels,digest.hexdigest()


def positions(m,edges,order):
    pos={1<<t:j for j,t in enumerate(order,1)}
    bad=set()
    for edge in edges:
        x=edge
        last=0
        while x:
            y=x&-x
            last=max(last,pos[y])
            x-=y
        bad.add(last)
    return [i for i in range(1,m+1) if i not in bad]


def degrees(m,edges):
    blocked=set(edges)
    B={j for j in range(m) if 1<<j in blocked}
    deg=sorted(sum(((1<<j)|(1<<i)) not in blocked for j in B) for i in range(m) if i not in B)
    return [i+d for i,d in enumerate(deg,1)]


def run(save):
    proc=psutil.Process()
    proc.cpu_affinity([proc.cpu_affinity()[-1]])
    cases=[e for e in cohort(enrollment_only=True) if e["shape"] in ("4-64","5-64")]
    need(len(cases)==128,"short reference cohort")
    report=[]
    counts=Counter()
    with build() as lib:
        for e in cases:
            seed=e["seed"]
            payload=(OUT/"bracket"/"models"/f"{seed}.json").read_bytes()
            profile=json.loads(gzip.decompress((OUT/"profiles"/f"{seed}.gz").read_bytes()))
            need(profile["sha"]==h(payload) and profile["n0"]==0,"source")
            if not profile["roots"]:continue
            w,folder,record=load(e)
            t=sc.prepare(lib,w)
            need(record["header"]["weights"]==json.loads(payload)["weights"],"signed scope")
            present={}
            for q,m,n,flag,upper,*candidates in profile["roots"]:
                if (q,m) not in present:
                    z=sc.enclosure(lib,t,q)
                    present[q,m]=[terms(t,z,q,m,reverse) for reverse in (False,True)]
                inner,outer,labels,trace=scan(t,q,m,n,*present[q,m])
                packed=gzip.decompress(oldfile(folder/f"q{q}.gz"))
                row=np.frombuffer(packed,"<i2").reshape((64,t.k,64,7))[m,n,:m]
                for j,order in enumerate((range(m),row[:,3].tolist(),row[:,5].tolist())):
                    need(positions(m,inner,order)==candidates[j],"primal identity")
                need(degrees(m,outer)==upper and int(bool(outer))==flag,"reverse identity")
                counts["roots"]+=1
                counts["positions_checked"]+=3*m
                for label,value in zip(("positive","negative","unresolved"),labels,strict=True):
                    counts[label]+=value
                counts["words"]+=sum(labels)
                report.append(dict(seed=seed,q=q,m=m,n=n,inner=inner,outer=outer,labels=labels,trace=trace))
            counts["models"]+=1
    need(counts["roots"]==256 and counts["words"]==6103480,"residual sizes")
    archive(DEST/"signs.gz",gzip.compress(wire(report),mtime=0),save)
    archive(DEST/"summary.json",wire(dict(counts)),save)
    print(counts)


if __name__=="__main__":run("--save" in sys.argv)
