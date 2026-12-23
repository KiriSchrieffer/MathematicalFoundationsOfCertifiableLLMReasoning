"""Independent F0-side census of every short root, using no old curve solver.

Read the archived nonpositives and the original order packets. Check all three
full rank words on actual failures and strict reverse obstructions, then obtain
an exact ideal value by direct positional equality or the new deletion procedure.
"""
from .base import E,F,OUT,source,records,receipt,need,sha
from .language import Language
from .recovery import maximum_union
from collections import Counter
from math import comb
from hashlib import sha256
from functools import lru_cache
import gzip,json,io,sys
import numpy as np


@lru_cache(None)
def gains(m,n):
    return [(r+1)**n-r**n for r in range(m)]


def top(m,n,forbidden):
    A=[x for x in range(m) if not forbidden[x]&(1<<x)]
    B=[x for x in range(m) if forbidden[x]&(1<<x)]
    widths=sorted(sum(1 for y in B if (forbidden[x]>>y)&1) for x in A)
    pos=[m-j-r for j,r in enumerate(widths)]
    return sum(gains(m,n)[t-1] for t in pos),list(reversed(pos))


def inputs(path,k,seed,report):
    signed=json.loads(source(path/"audit.json"))
    meta=json.loads(source(path/"truth.json"))
    need(signed["weights"]==report["weights"] and signed["entry"]["seed"]==seed,"model identity")
    blob=source(path/("fail.npy" if k==4 else "failed.npy.gz"))
    if k==4:need(sha(blob)==meta["fail_sha256"],"short ids")
    else:
        need(sha(blob)==meta["archive"]["sha256"],"five ids")
        blob=gzip.decompress(blob)
    f=io.BytesIO(blob)
    ids=np.load(f,allow_pickle=False)
    need(ids.ndim==1 and ids.dtype.str=="<u4" and (ids<64**k).all() and
         (ids[1:]>ids[:-1]).all() and not f.read(1),"universe")
    need(meta["failed"]==len(ids)==int(report["nonpositive"]),"F0")
    ties=set()
    for row in signed["truth"]["ties"]:
        if row["highest"]:
            code=0
            for x in row["tokens"]:code=64*code+x
            ties.add(code)
    need(len(ties)==int(report["ties"]),"tie count")
    return ids,ties


def grouper(ids,k):
    # Split sorted concrete words by (last, maximum, number of low prefix choices).
    # Keep true sequences rather than grouping distinct supports alone.
    last=ids%64
    rest=ids//64
    high=last.copy()
    for i in range(k-1):
        high=np.maximum(high,(rest>>(6*i))%64)
    count=np.zeros(len(ids),np.uint32)
    for i in range(k-1):count+=((rest>>(6*i))%64)<high
    bucket=(last*64+high)*k+count
    idx=np.argsort(bucket,kind="stable")
    limits=np.r_[0,np.flatnonzero(np.diff(bucket[idx]))+1,len(ids)]
    pieces={}
    for a,b in zip(limits,limits[1:]):
        pos,n=divmod(int(bucket[idx[a]]),k)
        q,m=divmod(pos,64)
        need(0<=q<=m<64 and n<=k-1-(q!=m),"partition")
        pieces[q,m,n]=ids[idx[a:b]]
    return pieces


def matrix(words,m,n,k,ties):
    # For positive n construct every actual single/pair, with separate flags
    # for strict witnesses in case a target tie has the same support.
    ordinary=[0]*m
    strict=[0]*m
    toks=[]
    placement=[]
    for j in range(1,k):
        t=(words>>(6*j))%64
        toks.append(t)
        placement.append(t!=m)
    a=np.stack(toks)
    ok=np.stack(placement)
    low=a.T[ok.T].reshape(len(words),n)
    need(int(low.max())<m,"low positions")
    small,big=low.min(axis=1),low.max(axis=1)
    eligible=((low==small[:,None])|(low==big[:,None])).all(axis=1)
    def fill(indices,out):
        codes=np.unique(64*small[indices]+big[indices])
        for z in codes.tolist():
            x,y=divmod(z,64)
            out[x]|=1<<y
            out[y]|=1<<x
    fill(eligible,ordinary)
    known=~np.isin(words,list(ties)) if ties else np.ones(len(words),bool)
    if ties:fill(eligible&known,strict)
    else:strict=ordinary
    return ordinary,strict,low,int(known.sum())


def charge(row,m,n,low):
    vals=[]
    slots=[]
    weights=gains(m,n)
    for j in (2,4,6):
        order=list(range(m)) if j==2 else row[:,j-1].tolist()
        labels=row[:,j].tolist()
        need(sorted(order)==list(range(m)) and set(labels)<={0,1},"legal order")
        vals.append(sum(x*y for x,y in zip(weights,labels,strict=True)))
        slots.append([i+1 for i,t in enumerate(labels) if t])
        if low is not None and vals[-1]:
            rank=np.empty(m,np.uint8)
            rank[order]=np.arange(m,dtype=np.uint8)
            occupied=np.unique(rank[low].max(axis=1))
            need(not np.any(row[occupied,j]),"F0 nonpositive certified")
    return max(vals),slots


def model(seed,old,short,residual,flags):
    k,v=map(int,old["shape"].split("-"))
    path=E/"results"/"confirm_v1"/"proof"/old["shape"]/str(seed)
    ids,ties=inputs(path,k,seed,short)
    groups=grouper(ids,k)
    packed=gzip.decompress(source(F/f"results/bracket/short/{seed}.gz"))
    need(sha(packed)==old["outer_mask"],"reverse record")
    rev=np.frombuffer(packed,"<u8").reshape(64,64,k,65)
    tally=Counter()
    hh=sha256()
    def accumulate(size,volume,delivered,outer,inner_opt,actual,access):
        need(0<=delivered<=inner_opt<=actual<=access<=volume,"capacity chain")
        tally["mass"]+=size*volume
        tally["lower"]+=size*delivered
        tally["upper"]+=size*outer
        tally["search"]+=size*(inner_opt-delivered)
        tally["arithmetic"]+=size*(actual-inner_opt)
        tally["joint"]+=size*(access-actual)
        tally["union"]+=size*access
    for q in range(64):
        raw=gzip.decompress(source(path/f"orders/q{q}.gz"))
        hh.update(raw)
        data=np.frombuffer(raw,"<i2").reshape(64,k,64,7)
        for m in range(q,64):
            key=q,m,0
            words=groups.pop(key,None)
            zero=int(data[m,0,0,2])
            neg=int(rev[q,m,0,64])
            need(neg in (0,1) and zero+neg==1 and zero==int(words is None) and
                 (words is None or (len(words)==1 and int(words[0]) not in ties)),"n=0")
            tally["singletons"]+=1
            accumulate(1,1,zero,zero,zero,zero,zero)
            if not m:continue
            for n in range(1,k-int(q!=m)):
                tally["positive_n_roots"]+=1
                key=q,m,n
                words=groups.pop(key,None)
                signed=rev[q,m,n,:m].tolist()
                anyneg=int(rev[q,m,n,64])
                low=None
                strict_total=0
                if words is None:
                    truth=[0]*m
                    negatives=[0]*m
                else:
                    truth,negatives,low,strict_total=matrix(words,m,n,k,ties)
                    tally["checked_nonpositive_members"]+=len(words)
                need(anyneg in (0,1) and (not anyneg or strict_total>0),"false whole obstruction")
                if any(signed):
                    need(anyneg and all(not (x&~y) for x,y in zip(signed,negatives,strict=True)),
                         "bad strict witness")
                    for a,x in enumerate(signed):
                        if x&(1<<a):
                            need(x==(1<<a),"extra same-row flags")
                            tally["negative_pure"]+=1
                        else:
                            need(all((signed[y]>>y)&1 for y in range(m) if x>>y&1),"bad pair")
                            tally["negative_pair"]+=x.bit_count()
                price,slots=charge(data[m,n,:m],m,n,low)
                mass=m**n
                U,pos=(top(m,n,signed) if any(signed) else (mass,list(range(1,m+1))))
                real_hi=top(m,n,truth)[0] if words is not None else mass
                need(price<=real_hi<=U,"positions")
                if price==U:
                    need(key not in residual and pos in slots,"saturation or missing position vector")
                    tally["closed_by_position"]+=1
                    inner=ideal=union=price
                else:
                    rec=residual.pop(key)
                    f=flags.pop(key)
                    need(f==[anyneg,pos,*slots],"four profiles")
                    observed=words.astype("<u4").tobytes() if words is not None else b""
                    need(sha(observed)==rec["id_hash"],"concrete reference disagreement")
                    inner=Language(m,rec["inner"]).values(n)[-1]
                    ideal=Language(m,rec["true_edges"]).values(n)[-1]
                    union=maximum_union(m,n,set(rec["true_edges"]))
                    need(ideal<=real_hi,"true optimum upper")
                    tally["residuals"]+=1
                accumulate(comb(k-1,n),mass,price,U,inner,ideal,union)
    need(hh.hexdigest()==old["order"] and not groups and not residual and not flags,"unaccounted")
    need(tally["lower"]==int(old["primal_full"]) and tally["upper"]==int(old["outer_upper_full"]) and
         tally["mass"]==64**k and tally["closed_by_position"]==int(old["roots_yes"]) and
         tally["negative_pure"]==int(old["upper_bad_pure"]) and
         tally["negative_pair"]==int(old["upper_bad_cross"]),"tally")
    tally["nonpositive"]=len(ids)
    tally["individual"]=64**k-len(ids)-tally["union"]
    tally["ties"]=len(ties)
    return tally


def run(save):
    short={int(x["seed"]):x for x in records("short_audit/models.csv")}
    old={int(x["seed"]):x for x in records("bracket/models.csv")}
    panels={k:Counter() for k in ("4-64","5-64")}
    fresh={}
    for x in json.loads((OUT/"residuals.json").read_bytes())["roots"]:
        seed,q,m,n=x["key"]
        fresh.setdefault(seed,{})[q,m,n]=x
    results={}
    for i,seed in enumerate(sorted(short),1):
        profiles=records(f"profiles/{seed}.gz")
        flags={tuple(x[:3]):x[3:] for x in profiles["roots"]}
        tally=model(seed,old[seed],short[seed],fresh.pop(seed,{}),flags)
        panels[old[seed]["shape"]].update(tally)
        results[seed]=tally
        if i%32==0:print(i,seed,flush=True)
    need(not fresh and len(results)==128,"roster")
    for rec in records("optimal/models.csv"):
        result=results.pop(int(rec["seed"]))
        for field,ref in (("individual","individual"),("joint","joint"),("search","solver"),
                          ("arithmetic","numerical"),("mass","inputs"),("lower","delivered")):
            need(result[field]==int(rec[ref]),("attribution",rec["seed"],field))
    need(not results,"missing models")
    receipt("census.json",panels,save)
    print(panels)


if __name__=="__main__":run("--save" in sys.argv)
