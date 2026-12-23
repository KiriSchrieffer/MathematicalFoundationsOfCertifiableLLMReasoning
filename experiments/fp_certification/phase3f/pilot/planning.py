"""Post-hoc design diagnostic. Takes only the earlier order proofs and model weights.

Four endpoints use the pre-existing S1 choice-v1 language. The new outer
sets are computed before the separate optional short-domain label audit.
"""
from .base import (oldfile,cohort,load,build,archive,neg,pack,sc,choice,need,OUT,SHAPES,
                   endpoints,mass,wire,csv_bytes,BUDGETS)
from collections import Counter
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from statistics import median
import argparse,gzip,psutil
import numpy as np

DEST=OUT/"bracket"
KEYS=("query","n0","n0_yes","n0_open","n0_unary","roots","roots_yes","roots_no","roots_open",
      "roots_mass","yes_mass","no_mass","open_mass","exposed","exposed_yes","exposed_no","exposed_open",
      "exposed_mass","exposed_yes_mass","exposed_no_mass","exposed_open_mass","upper_planes","upper_bad_pure",
      "upper_bad_cross","tight_negative_atoms","tight_negative_pure","tight_negative_cross",
      "no_bad_seen","original_tight","uncertain_pure","whole_pass")


def degrees(m,mask):
    bad=0
    for a,x in enumerate(mask):
        if x&(1<<a):
            need(x==1<<a,"invalid singleton")
            bad|=x
    counts=[]
    r=bad.bit_count()
    edges=0
    for a,x in enumerate(mask):
        if bad>>a&1:continue
        need(x&~bad==0,"edge to non-B")
        counts.append(r-x.bit_count())
        edges+=x.bit_count()
    counts.sort()
    return [i+1+z for i,z in enumerate(counts)],r,edges


def read_masks(reverse,m,n,v):
    part=reverse[m,n,:m]
    if v==64:return part[:,0].tolist()
    return [int(lo)+(int(hi)<<64) for lo,hi in part.tolist()]


def analyse(q,k,v,arr,reverse,tot):
    tot["query"]+=1
    for m in range(q,v):
        zero=int(arr[m,0,0,2])
        up=1-int(reverse[m,0,v,0])
        need(zero<=up,"nonpositive sole input")
        tot["n0"]+=1
        tot["n0_yes" if zero==up else "n0_open"]+=1
        tot["n0_unary"]+=1-up
        for key in BUDGETS:
            tot["primal_"+key]+=zero
            tot["inner_upper_"+key]+=zero
            tot["outer_upper_"+key]+=up
        if not m:continue
        for n in range(1,k-int(q<m)):
            state=arr[m,n,:m].T.tolist()
            signed=[x for x in state[1] if x>0]
            W=mass(k,n,v)
            volume=W[m]
            if len(signed)==m and all(state[2]):
                have=known=[volume]*4
            else:
                estimates=[endpoints([i+1 for i,t in enumerate(state[j]) if t],m,W) for j in (2,4,6)]
                have=[max(x) for x in zip(*estimates,strict=True)]
                known=endpoints(signed,m,W)
                # For zero cuts the old full-root result decides the inner optimum exactly.
                known[0]=have[0]
            occupied=int(reverse[m,n,v,0])
            if not occupied:
                cap=[volume]*4
                r=edges=0
                tot["no_bad_seen"]+=1
            else:
                mask=read_masks(reverse,m,n,v)
                cols,r,edges=degrees(m,mask)
                cap=endpoints(cols,m,W)
                cap[0]=0
            need(0<=r<=m-len(signed),"incompatible positive and negative masks")
            need(all(0<=a<=b<=c<=volume for a,b,c in zip(have,known,cap,strict=True)),
                         ("bracket failure",q,m,n,have,known,cap))
            tot["roots"]+=1
            tot["roots_mass"]+=volume
            tot["whole_pass"]+=int(have[0]==volume)
            tot["original_tight"]+=int(have[-1]==known[-1])
            tot["upper_bad_pure"]+=r
            tot["upper_bad_cross"]+=edges
            tot["uncertain_pure"]+=m-len(signed)-r
            tot["upper_planes"]+=occupied
            status="yes" if have[-1]==cap[-1] else ("no" if have[-1]<known[-1] else "open")
            tot["roots_"+status]+=1
            tot[status+"_mass"]+=volume
            if status=="yes":
                tot["tight_negative_pure"]+=r
                tot["tight_negative_cross"]+=edges
                tot["tight_negative_atoms"]+=r+edges
                need(have==cap,"full attainment must imply all tested budgets")
            exposed=n>=2 and 0<len(signed)<m
            if exposed:
                tot["exposed"]+=1
                tot["exposed_mass"]+=volume
                tot["exposed_"+status]+=1
                tot["exposed_"+status+"_mass"]+=volume
            for t,a,b,c in zip(BUDGETS,have,known,cap,strict=True):
                tot["primal_"+t]+=a
                tot["inner_upper_"+t]+=b
                tot["outer_upper_"+t]+=c
                tot["matched_"+t]+=int(a==c)
                tot["matched_mass_"+t]+=volume*int(a==c)
                tot["exposed_matched_"+t]+=int(exposed and a==c)


def solve(entry,lib,save=False):
    total=Counter({k:0 for k in KEYS})
    w,d,p=load(entry)
    seed=entry["seed"]
    k,v,_=p["header"]["shape"]
    t=sc.prepare(lib,w)
    sha,anti=sha256(),sha256()
    payload=[]
    for q in range(v):
        packet=gzip.decompress(oldfile(d/f"q{q}.gz"))
        sha.update(packet)
        arr=np.frombuffer(packet,"<i2").reshape(v,k,v,7)
        z=sc.enclosure(lib,t,q)
        choice.verify(lib,t,q,z,arr)
        witness=neg(lib,t,q,z)
        blob=pack(witness)
        anti.update(blob)
        if k<=5:payload.append(blob)
        analyse(q,k,v,arr,witness,total)
    need(sha.hexdigest()==p["content"],"choice seal")
    initial=p["results"]
    need(total["n0"]+total["roots_mass"]==v**k==initial["inputs"] and
        total["roots"]==initial["roots"] and total["original_tight"]==initial["exact_full"] and
        total["roots_yes"]+total["roots_no"]+total["roots_open"]==total["roots"],"root ledger")
    for tag in BUDGETS:
        need(total["primal_"+tag]==initial["adaptive_"+tag],"recorded primal")
        if tag!="0":need(total["inner_upper_"+tag]==initial["upper_"+tag],"recorded upper")
        if tag=="0":need(total["primal_0"]==total["inner_upper_0"]<=initial["upper_0"],"whole")
    if payload:
        archive(DEST/"short"/(str(seed)+".gz"),gzip.compress(b"".join(payload),compresslevel=4,mtime=0),save)
    result=dict(shape=entry["shape"],seed=seed,domain=v**k,weights=p["header"]["weights"],
        order=p["content"],outer_mask=anti.hexdigest(),**dict(total))
    archive(DEST/"models"/(str(seed)+".json"),wire(result),save)
    return result


def chunk(entries,cores,save):
    psutil.Process().cpu_affinity([cores])
    with build() as lib:
        jobs=[]
        for e in entries:
            raw=solve(e,lib,save)
            jobs.append(raw)
            print(e["shape"],e["seed"],"ok",flush=True)
    return jobs


def summary(rows):
    result={}
    for name,n in SHAPES:
        items=[r for r in rows if r["shape"]==name]
        need(len(items)==n and len({r["weights"] for r in items})==n,"queue")
        counts={k:sum(r[k] for r in items) for k,v in items[0].items() if type(v) is int and k!="seed"}
        def interval(b):
            diff=[100*(r["outer_upper_"+b]-r["primal_"+b])/r["domain"] for r in items]
            return dict(same_model_count=diff.count(0),mean_pp=sum(diff)/n,median_pp=median(diff),
                        max_pp=max(diff),min_pp=min(diff))
        result[name]=dict(models=n,totals=counts,gap={b:interval(b) for b in BUDGETS})
    return result


def driver(save,threads):
    all_models=cohort()
    cpus=psutil.Process().cpu_affinity()
    count=min(len(cpus),threads)
    with ProcessPoolExecutor(max_workers=count) as pool:
        tasks=[pool.submit(chunk,all_models[i::count],cpus[(i*len(cpus))//count],save)
               for i in range(count)]
        rows=sorted([r for fut in tasks for r in fut.result()],key=lambda x:x["seed"])
    report=summary(rows)
    archive(DEST/"summary.json",wire(report),save)
    archive(DEST/"models.csv",csv_bytes(rows),save)
    print({k:v["gap"]["full"] for k,v in report.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--save",action="store_true")
    ap.add_argument("--workers",type=int,default=4,choices=range(1,9))
    a=ap.parse_args()
    driver(a.save,a.workers)
