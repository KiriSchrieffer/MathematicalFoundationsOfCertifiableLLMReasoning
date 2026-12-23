"""Post-seal direct outer-label and lower-envelope checks. No production optimizer imported."""
from ..trial import config as c
from ..residue import replay as v
from ..residue.review import fixed as alt
from ..residue.review.runtime import ref
from ..trial.config import require,wire,write,read,gzread,signature,digest
from collections import Counter
from itertools import product
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
import sys,psutil

I=ref.ONE
DIR=c.ROOT/"residue"/"test"


def activation(w,x):
    r=[ref.add(p,w["E"][t]) for t,p in zip(x,w["P"],strict=True)]
    q=ref.linear(r[-1],w["Q"])
    k=[ref.linear(z,w["K"]) for z in r]
    s=[ref.rn(ref.dot(q,col)*I,ref.sqrt_int(len(q))) for col in k]
    hs=[ref.exp_negative(ref.rn(val-max(s))) for val in s]
    d=ref.total(hs)
    return tuple(ref.linear([ref.rn(z*I,d) for z in hs],[ref.linear(z,w["V"]) for z in r]))


def one_step(A,B,g,L,R):
    def update(a,z):
        l,h=ref.rn(a[0]+z),ref.rn(a[1]+z)
        return l,h,(1<<600 if l==h else 1<<max(0,max(0,l,-h).bit_length()-24))
    for x,y in zip(L,R,strict=True):
        g=alt.minimum(A,B,g,[x],[y])[0]
        A,B=update(A,x),update(B,y)
    return g


def single(seed):
    f=DIR/str(seed)
    receipt=read(f/"closed.json")
    require(all(digest(f/p)==d for p,d in receipt["digests"].items()),"ledger")
    w=c.decode_weight((f/"model.npz").read_bytes(),"5-64")
    proof=gzread(f/"proof.gz")
    table=gzread(f/"groups.json.gz")
    data=read(f/"post.json")["rows"]
    require(proof["model"]==signature(w)==table["source"],"source mismatch")
    ck=v.v.Checker(w)
    count=Counter()
    details=[]
    for item,g in zip(proof["body"],data,strict=True):
        no=g["no"]
        current=table["groups"][no]
        rows=current["axes"]
        m=max(map(max,rows))
        q=rows[-1][0]
        require(item["group"]==no and current["fixed"],"scope")
        oracle=v.basis(ck,rows,m,q)
        checks=set()
        starts=[]
        naive=[]
        blocked=False
        for e in item["directions"]:
            j=e["rival"]
            cand=v.unresolved(ck,m,q,j,rows,oracle,e["price"],item["cap"])
            if cand is None:
                require(e["states"] is None,"budget")
                blocked=True
                continue
            checks.update(cand)
            points=sorted({activation(w,x) for x in cand})
            require(signature(points)==e["z"],"independent Z")
            setups=[v.prefix(ck,m,q,j,oracle[2],oracle[3],k) for k in range(32,0,-1)] if points else []
            for z,path in zip(points,e["states"],strict=True):
                y=ref.add(ref.add(w["P"][-1],w["E"][q]),ref.linear(z,w["O"]))
                left,right=ck.U[m],ck.U[j]
                answer=ref.dot(y,left)-ref.dot(y,right)
                best=prior=32
                for offset,(step,(a,b,col,bias)) in enumerate(zip(path,setups,strict=True)):
                    k=32-offset
                    g0=-((-bias-sum(i*d for i,d in zip(z,col,strict=True)))//(I*I))
                    require(g0==step["floor"]<=ref.dot(y[:k],left[:k])-ref.dot(y[:k],right[:k]),"prefix")
                    if not offset:
                        lo=old=g0
                    else:
                        A=(a.lo,a.hi,a.step)
                        B=(b.lo,b.hi,b.step)
                        L=[ref.rn(x*t,I) for x,t in zip(y[k:],left[k:],strict=True)]
                        R=[ref.rn(x*t,I) for x,t in zip(y[k:],right[k:],strict=True)]
                        lo=alt.minimum(A,B,g0,L,R)[0]
                        old=one_step(A,B,g0,L,R)
                        count["suffixes"]+=1
                        count["old_steps"]+=offset
                        count["raised"]+=int(lo>old)
                        count["turned"]+=int(lo>0>=old)
                        require(lo==step["suffix"]["value"],"suffix mismatch")
                    require(step["old"]==old<=lo<=answer,"wrong directed interval")
                    if old>0:prior=min(prior,offset)
                    if lo>0:best=min(best,offset)
                starts.append(best)
                naive.append(prior)
        require(g["blocked"]==blocked and
                (32 if blocked else max(starts,default=0))==g["minimum_linked"] and
                (32 if blocked else max(naive,default=0))==g["minimum_old"],"stopping width")
        count["groups"]+=1
        count["states"]+=len(starts)
        count["paid_union"]+=len(checks)
        count["multi_direction_full"]+=int(len(item["directions"])>1 and len(checks)==g["mass"])
        if g["linked"] and not g["before"]:count["novel"]+=1
        if g["newly"] or g["linked_only"] or g["all_strict"] and not g["before"]:
            worst=None
            concrete=0
            for x in product(*rows):
                logits=ref.forward(w,x)
                rival=max((i for i in range(len(logits)) if i!=m),key=lambda k:logits[k])
                gap=logits[m]-logits[rival]
                require(gap>0,"nonpositive group")
                candidate=(gap,x,rival)
                if worst is None or candidate<worst:worst=candidate
                concrete+=1
            require(concrete==g["mass"],"missed")
            details.append(dict(seed=seed,group=no,axes=rows,critical=worst[1],rival=worst[2],
                gap=str(Fraction(worst[0],I)),members=concrete,exceptions=len(checks),states=len(starts),
                sum_linked=g["pay_linked"],sum_old=g["pay_old"],prior=g["before"],
                starts=Counter(starts),old=Counter(naive),cap=item["cap"],
                min_column=g["minimum_linked"],old_column=g["minimum_old"],new=g["newly"]))
            count["complete_forward"]+=concrete
    return dict(seed=seed,closed=digest(f/"closed.json"),counts=dict(count),details=details)


def worker(entries,i):
    psutil.Process().cpu_affinity([[13,14,16,20][i]])
    return [single(e["seed"]) for e in entries]


def run(save):
    entries=read(c.ROOT/"residue"/"registered.json")["policy"]["training"]["ordered"]
    require(len(entries)==64,"incomplete list")
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(worker,entries[i::4],i) for i in range(4)]
        cases=sorted((z for f in futures for z in f.result()),key=lambda q:q["seed"])
    totals=Counter()
    for z in cases:totals.update(z["counts"])
    require([v["closed"] for v in cases]==read(DIR/"receipts.json"),"identity")
    obj=dict(cases=cases,totals=dict(totals))
    path=Path(__file__).with_name("suffix_audit.json")
    if save:write(path,wire(obj))
    else:require(path.read_bytes()==wire(obj),"version")
    print(dict(totals))


if __name__=="__main__":run("--save" in sys.argv)
