"""How much does mixed-pair evidence change the full-order upper limit?

Uses saved short masks only, with no nonpositive label file or competitor scores.
"""
from .base import OUT,BUDGETS,SHAPES,csv_bytes,wire,archive,h,need,comb
from statistics import median
from collections import Counter
import csv,sys,json,gzip,psutil
import numpy as np


def one(row):
    k,v=map(int,row["shape"].split("-"))
    need(k in (4,5) and v==64,"domain")
    seed=int(row["seed"])
    data=gzip.decompress((OUT/"bracket"/"short"/f"{seed}.gz").read_bytes())
    need(h(data)==row["outer_mask"],"upper archive")
    masks=np.frombuffer(data,"<u8").reshape(v,v,k,v+1)
    per=Counter()
    for index in np.flatnonzero(masks[:,:,:,v]).tolist():
        base,n=divmod(index,k)
        q,m=divmod(base,v)
        if not n:
            per["n0"]+=1
            continue
        bits=masks[q,m,n,:m].tolist()
        bad=[i for i in range(m) if bits[i]>>i&1]
        s=len(bad)
        degrees=sorted(bin(t).count("1") for i,t in enumerate(bits) if i not in bad)
        mult=comb(k-1,n)
        # Descending upper positions r_j=m-j-f_j. Here j starts at zero.
        best=sum(mult*((m-j-f)**n-(m-j-f-1)**n) for j,f in enumerate(degrees))
        one=(m**n-s**n)*mult
        need(0<=best<=one and len(degrees)==m-s,"arity")
        per["pure"]+=s
        per["pairs"]+=sum(degrees)
        per["unary_reject"]+=mult*s**n
        per["pair_tightening"]+=one-best
        per["pair_active_roots"]+=int(one>best)
    D=v**k
    lower=int(row["primal_full"])
    u0=D-per["n0"]
    u1=u0-per["unary_reject"]
    u2=u1-per["pair_tightening"]
    need(u2==int(row["outer_upper_full"]) and per["pure"]==int(row["upper_bad_pure"]) and
          per["pairs"]==int(row["upper_bad_cross"]),"cap inconsistency")
    return dict(seed=seed,shape=row["shape"],domain=D,n0_upper=u0,only_pure=u1,plus_pair=u2,lower=lower,
                unary_gap=u1-lower,after_gap=u2-lower,**per)


def run(save):
    psutil.Process().cpu_affinity([psutil.Process().cpu_affinity()[-1]])
    with (OUT/"bracket"/"models.csv").open(encoding="utf-8") as f:
        models=[one(r) for r in csv.DictReader(f) if r["shape"] in ("4-64","5-64")]
    report={}
    for shape,n in SHAPES[:2]:
        rows=[r for r in models if r["shape"]==shape]
        need(len(rows)==n,"roster")
        den=sum(r["domain"] for r in rows)
        d1=sum(r["unary_gap"] for r in rows)
        d2=sum(r["after_gap"] for r in rows)
        report[shape]=dict(n=n,unary_mean_pp=100*d1/den,after_mean_pp=100*d2/den,
             changed_roots=sum(r.get("pair_active_roots",0) for r in rows),
             wins=sum(r["unary_gap"]>r["after_gap"] for r in rows),
             pure_witnesses=sum(r.get("pure",0) for r in rows),
             pair_witnesses=sum(r.get("pairs",0) for r in rows),
             removed_upper_mass=d1-d2)
    archive(OUT/"ablation"/"summary.json",wire(report),save)
    archive(OUT/"ablation"/"models.csv",csv_bytes(models),save)
    print(report)


if __name__=="__main__":run("--save" in sys.argv)
