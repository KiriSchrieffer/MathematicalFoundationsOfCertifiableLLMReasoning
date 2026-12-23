"""Unblind the 3F.1 audit only AFTER the new weight-only submission is bound."""
from .seal import bind,get,check,HERE,PHASE,sha
from .batch import put
from ...phase3f1.base import records,F,E
from ...phase3f1.census import inputs,grouper,matrix,charge
from math import comb
from collections import Counter,defaultdict
from statistics import median
import sys,json,zlib,base64,numpy as np

PRIOR="74258f795e28009e712d6c3e7d593cb1a9ae6cf53e69ee4f0a7e0f75f9044577"
SUBMISSION="036144988fd78875a1e8cc5207337d27252b18e8a060c22b5dd8a7b03d682272"


def reviewed(filename):
    path=F.parent/"phase3f1"
    header=(path/"INVENTORY.json").read_bytes()
    check(sha(header)==PRIOR,"prior review identity")
    key="data/"+filename+".json"
    raw=(path/key).read_bytes()
    check(json.loads(header)["objects"][key]==[len(raw),sha(raw)],"review source")
    return json.loads(raw)


def code(seq):
    x=0
    for t in seq:x=64*x+t
    return x


def negative_at(ids,seq):
    z=code(seq)
    i=np.searchsorted(ids,z)
    return i<len(ids) and int(ids[i])==z


def members(path,meta,ids,ties,tally):
    """Independent reader for the compact rank bits, checking every archived negative."""
    k=meta["shape"][0]
    groups=grouper(ids,k)
    matched=0
    for line in (path/"interval.bnd").read_bytes().splitlines()[1:-2]:
        _,q,_,_,b64=json.loads(line)
        raw=zlib.decompress(base64.b64decode(b64))
        pointer=(64-q)*24
        while pointer<len(raw):
            a,m,n,occ=raw[pointer:pointer+4]
            check(a==q,"query layout")
            pointer+=4
            failed=groups.pop((q,m,n),None)
            if failed is not None:matched+=len(failed)
            if n==0:
                check(raw[pointer]==int(failed is None) and occ==int(failed is not None),"singleton")
                pointer+=1
                continue
            span=(m+7)//8
            first=raw[pointer:pointer+m]
            second=raw[pointer+m:pointer+2*m]
            pointer+=2*m
            flags=raw[pointer:pointer+3*span]
            pointer+=3*span
            masks=raw[pointer:pointer+span*m]
            pointer+=span*m
            step_count=raw[pointer]
            pointer+=1+step_count*(1+2*((int(m**n).bit_length()+7)//8))
            if failed is None:
                check(not occ and not any(masks),"bad negative at all-positive root")
                continue
            _,strict,low,num=matrix(failed,m,n,k,ties)
            check(not occ or num>0,"tie used as negative")
            for j in range(m):
                val=int.from_bytes(masks[j*span:j*span+span],"little")
                check(not (val&~strict[j]),"false reverse obligation")
                tally["checked_reverse_types"]+=val.bit_count()
            packed=np.zeros((m,7),np.int16)
            packed[:,3]=np.frombuffer(first,np.uint8)
            packed[:,5]=np.frombuffer(second,np.uint8)
            for t in range(3):
                bits=int.from_bytes(flags[span*t:span*(t+1)],"little")
                packed[:,2*t+2]=[bits>>i&1 for i in range(m)]
            charge(packed,m,n,low)
        check(pointer==len(raw),"query truncation")
    check(matched==len(ids) and not groups,"all IDs accounted for")
    tally["negative_ids"]+=matched
    tally["ties"]+=len(ties)


def run(save):
    check(bind(False)==SUBMISSION,"scope must be sealed first")
    bridge={x["seed"]:x for x in reviewed("bridge")["models"]}
    short={int(x["seed"]):x for x in records("short_audit/models.csv")}
    old=records("optimal/roots.gz")
    truth={tuple(row[z] for z in ("seed","q","m","n")):row for row in old}
    labels={tuple(r["key"]):r for r in reviewed("residuals")["roots"]}
    exact={x["seed"]:x for x in get("supplements")}
    probes={x["seed"]:x["witnesses"] for x in get("probes")["observations"]}
    groups=defaultdict(Counter)
    values=defaultdict(list)
    for meta,row in zip(get("models"),get("check"),strict=True):
        seed=row["seed"]
        k,v,_=meta["shape"]
        name=f"{k}-{v}"
        tally=groups[name]
        prior=bridge.pop(seed)
        shift=row["summary"][-1]
        check(row["lo"]==prior["lower"] and row["hi"]==prior["upper"] and
              shift==prior["arbitrary_budget_gap"],"bounds not replicated")
        tally["models"]+=1
        tally["domain"]+=v**k
        tally["unresolved_n_positive"]+=prior["facts"]["gaps"]
        tally["unresolved_n0"]+=prior["facts"]["n0_too_wide"]
        tally["within_001pp"]+=int(10000*shift<=v**k)
        tally["full_slack"]+=row["hi"][-1]-row["lo"][-1]
        values[name].append(100*shift/v**k)
        if seed not in short:continue
        s=short[seed]
        raw=E/f"results/confirm_v1/proof/{name}/{seed}"
        ids,ties=inputs(raw,k,seed,s)
        loc=PHASE/f"corpus/{seed}"
        members(loc,meta,ids,ties,tally)
        for p in probes[seed].values():
            check(negative_at(ids,p["input"]) and code(p["input"]) not in ties,"probe not strict")
            tally["negative_examples"]+=1
        item=exact.pop(seed)
        truth_count=v**k-len(ids)
        missing=truth_count-row["lo"][-1]
        forced=max(0,truth_count-row["hi"][-1])
        tally["primary_both"]+=int(shift*10000<=v**k and missing>0 and 20*forced>=19*missing)
        for kind,data in item["extensions"].items():
            frames=(loc/(kind+".x")).read_bytes().splitlines()[1:-2]
            curve=row["lo"].copy()
            observed=0
            gap=0
            for record in map(json.loads,frames):
                _,q,m,n,counts,finger,claims,endpoints,wits,lower=record
                key=seed,q,m,n
                raw=truth[key]
                actual=raw["truth"]["values"]
                check(counts==labels[key]["signs"] and actual==endpoints[-1][2]==endpoints[-1][3],
                     "wrong root optimum")
                check(all(l<=c<=u for l,c,u in zip(raw["lo"],actual,raw["hi"],strict=True)),
                     "truth not bracketed")
                off=raw["mult"]
                check(off==comb(k-1,n),"mass")
                gap+=off*max(c-l for c,l in zip(actual,raw["lo"]))
                for b in range(len(curve)):
                    j=min(m-1,b)
                    curve[b]+=off*(actual[j]-raw["lo"][j])
                for h,points in claims:
                    for x,j,status,logits in points:
                        real=0 if code(x) in ties else 2 if negative_at(ids,x) else 1
                        check(real==status,"point oracle")
                        observed+=1
                if kind=="min":
                    tally["budget_witnesses"]+=len(wits)
                    tally["residuals"]+=1
            check(data["totals"][-1]==curve and data["totals"][-2]==gap and
                  data["totals"][3]==observed,"exact budget curve")
            tally[kind+"_point_records"]+=observed
        tally["recovered"]+=1
        tally["exact_uniform_improvement"]+=curve[-1]-row["lo"][-1]
        tally["true_gap_within_001pp"]+=int(10000*gap<=v**k)
    check(not bridge and not exact,"coverage")
    for k,lst in values.items():
        groups[k]["gap_mean_pp"]=sum(lst)/len(lst)
        groups[k]["gap_median_pp"]=median(lst)
        groups[k]["gap_max_pp"]=max(lst)
    put(HERE/"reference.json",dict(submission=SUBMISSION,prior=PRIOR,groups=dict(groups)),save)
    print([(k,x["models"],x["within_001pp"],x.get("recovered")) for k,x in groups.items()])


if __name__=="__main__":run("--save" in sys.argv)
