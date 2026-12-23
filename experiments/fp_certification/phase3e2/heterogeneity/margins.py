"""Retrospective integer F-graph margins on all frozen low-positive inputs only."""
from fractions import Fraction as F
from collections import Counter
from itertools import product
from .archive import rows,RESULTS,Frozen,identifier,require,save_csv,perf_counter
from ..diagnostics.frozen import decode
from ...phase3c import arithmetic as fp


def recover(source,policy):
    # Use ledger final sets. Descendants inherit accepted directions.
    f4,h={},{}
    for _,d,axes,f,a,n,*_ in source.sets[policy]["records"]:
        if f and d==0:continue
        for x in product(*axes):
            i=identifier(x)
            if i in source.low:
                f4[i]=f
                h[i]=a
    return f4,h


def run(row):
    panel,seed=row["cohort"],int(row["seed"])
    old=Frozen(panel,seed)
    f,h=recover(old,"signal")
    b,m=recover(old,"middle")
    for y,k in ((f,"signal_F4_low"),(h,"signal_H_low"),(b,"middle_F4_low"),(m,"middle_H_low")):
        require(sum(y.get(i,1) for i in old.low)==int(row[k]),"low-positive split census")
    require(sum(h.get(i,1)-f.get(i,1) for i in old.low)==int(row["diff_H"]),
            "not all H gains are in the low-positive archive")
    limits=(5,12,30,100,500,1000,10000)
    for i in sorted(old.low):
        x=decode(i)
        y=fp.forward(old.w,x)
        target=max(x)
        j=max((k for k in range(64) if k!=target),key=y.__getitem__)
        gap=y[target]-y[j]
        require(0<gap and gap*100<=fp.ONE,"incorrect low member")
        level=next(s for s in limits if gap*1000000<=s*fp.ONE)
        yield dict(cohort=panel,seed=seed,input_id=i,target=target,rival=j,
                   strict_last=int(x[3]>max(x[:3])),margin=str(F(gap,fp.ONE)),
                   band_upper_micro=level,signal_H=h.get(i,1),signal_F4=f.get(i,1),
                   middle_H=m.get(i,1),middle_F4=b.get(i,1))
    fp.exp_neg.cache_clear()


if __name__=="__main__":
    clock=perf_counter()
    values=[]
    for k,r in enumerate(rows()):
        values.extend(run(r))
        if k%15==0:print(k,len(values),round(perf_counter()-clock,2),flush=True)
    require(len(values)==10054,"low-positive size")
    print(save_csv(RESULTS/"low_margins.csv",values))
