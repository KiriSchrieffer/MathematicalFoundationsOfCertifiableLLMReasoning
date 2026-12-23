"""Audit the necessary partition conditions using both old ledgers and F0 only retrospectively."""
from collections import Counter
from itertools import product
from time import perf_counter
from .archive import Frozen,rows,save_csv,RESULTS,identifier,last_greater,require


def by_model(row):
    record=dict(cohort=row["cohort"],seed=int(row["seed"]),weights=row["weight_sha256"])
    old=Frozen(record["cohort"],record["seed"])
    assignment={}
    out=Counter()
    for root,d,axes,f,h,n,*_ in old.signal:
        if d:continue
        g,lo,hi,N,stage,_=old.roots[root]
        q,m,t=g[0],g[1],g[5]
        require(stage>=0,"uncertified interior not covered by theorem")
        sizes=sorted((len(z) for z in axes), reverse=True)
        a,b,c,p=sizes
        require(c==p==1,"too many free axes")
        mid=(a-1).bit_length()+(b-1).bit_length()
        anycut=a+b-2
        special=(g[2]==3)
        require(n==a*b and (n<=4 or a<=16),"invalid depth-four shape")
        require(n<=4 or t>=12 or anycut<=4,"small arbitrary split")
        require(t>=16 or mid<=4,"small midpoint split")
        if not special:require(anycut<=3,"too many cuts on single free axis")
        if not h:
            out["initial_H_unknown"]+=n
            if special:out["last_H_unknown"]+=n
            if mid>4:
                out["positive_bound"]+=n
                out["both_long"]+=int(b>1)
            if anycut>4:out["negative_bound"]+=n
        for v in product(*axes):
            i=identifier(v)
            require(i not in assignment and last_greater(i)==special,"root shape")
            assignment[i]=(mid,anycut,t,h)
    verdict={}
    for policy in ("signal","middle"):
        state={}
        for number,d,axes,f,h,n,*_ in old.sets[policy]["records"]:
            if f and not d:continue
            ids=[identifier(x) for x in product(*axes)]
            reason="pass" if h else ("mixed" if any(i in old.fail for i in ids) else "pure")
            for i in ids:
                if i not in old.fail:state[i]=(reason,f)
        verdict[policy]=state
    low_gain=[]
    low_loss=[]
    for i,(md,ad,cut,h0) in assignment.items():
        if i in old.fail:continue
        sp,sf=verdict["signal"].get(i,("pass",1))
        mp,mf=verdict["middle"].get(i,("pass",1))
        agree=sp=="pass"
        old_ok=mp=="pass"
        if agree and not old_ok:
            require(md>4 and cut>=16 and not h0,"gain violates localized bound")
            low_gain.append(cut)
            out["gain_"+mp]+=1
        if old_ok and not agree:
            require(ad>4 and cut>=12 and not h0,"loss violates localized bound")
            low_loss.append(cut)
            out["loss_"+sp]+=1
        if sf>mf:require(md>4 and cut>=16,"F4 gain violates localized bound")
        if sf<mf:require(ad>4 and cut>=12,"F4 loss violates localized bound")
        if sp==mp=="mixed":out["common_mixed"]+=1
        if sp==mp=="pure":out["common_pure"]+=1
        if sp=="mixed" and mp=="pure":out["signal_mixed_middle_pure"]+=1
        if sp=="pure" and mp=="mixed":out["signal_pure_middle_mixed"]+=1
    require(len(low_gain)==int(row["split_gain"]) and len(low_loss)==int(row["split_loss"]),
            "split symmetric difference")
    return dict(**record,min_t_gain=min(low_gain,default=-1),min_t_loss=min(low_loss,default=-1),**out)


if __name__=="__main__":
    timer=perf_counter()
    table=[]
    for j,r in enumerate(rows()):
        table.append(by_model(r))
        if not j%20:print(j,round(perf_counter()-timer,2),flush=True)
    print(save_csv(RESULTS/"localize.csv",table))
