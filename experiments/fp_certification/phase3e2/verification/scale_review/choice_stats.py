"""Secondary census: recompute the budget DP, candidate coding, aliases and gap structure."""
from collections import Counter,defaultdict
import csv
from io import StringIO
from math import comb
from time import perf_counter
import argparse
from .choice_replay import (OUT,plan,read,receipt,messages,save,wire,require,
                            np,json,sha256)
from .choice_positions import dynamic,small,runs,gain
from .choice_evidence import reference,ids_for,sampled,strict_check


RULES=("natural","chain","peel")
ALL=(*RULES,"adaptive","upper")
B=("0","1","2","full")


def filekey(shape,seed):
    return shape+"-"+str(seed)


def csv_file(records):
    names=list(dict.fromkeys(k for row in records for k in row))
    stream=StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=names,restval=0)
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode("utf8")


def census(item,dp,repeat=False):
    shape,seed,key=item
    w,seal,audit,stage=receipt(*item)
    header=seal["header"]
    k,v,d=header["shape"]
    old,order,flags,sample=reference(shape,seed,header)
    errors,nfalse,f0digest=ids_for(shape,seed,w,repeat)
    used=checks=positive=0
    raw=Counter()
    extra=Counter()
    split=defaultdict(Counter)
    gaps=[]
    maximums={}
    allidx=[list(range(m)) for m in range(v)]
    full=[tuple(range(1,m+1)) for m in range(v)]
    captures=sha256()
    for q,x in messages(shape,seed,seal):
        require(np.array_equal(x[:,0,0,2]>0,flags[q,:,0,0]>=3) and
                np.array_equal(x[:,1:,:-1,2]>0,flags[q,:,1:,1:]>=3),"natural positions changed")
        su,sp=sampled(q,sample,x)
        checks+=su
        positive+=sp
        for m in range(q,v):
            require(order[q,m,:m].tolist()==allidx[m],"SCALE order not natural")
            zero=int(x[m,0,0,2])
            require(zero in (0,1) and x[m,0,0,4]==x[m,0,0,6]==zero,"empty rank")
            raw["inputs"]+=1
            raw["empty_accepted"]+=zero
            for price in B:
                for name in ALL:raw[name+"_"+price]+=zero
                extra["fixed_"+price]+=zero
            if (q,m,0) in errors:
                used+=strict_check(m,0,errors.pop((q,m,0)),None,None,None,zero)
            if not m:continue
            for n in range(1,k-int(q<m)):
                deg,stored,N,C,cs,P,ps=x[m,n,:m].T.tolist()
                good=[d for d in deg if d>=0]
                s=len(good)
                caps=tuple(t for t in stored if t>0)
                require(all(-1<=j<=m-s for j in deg) and
                        caps==tuple(i+t for i,t in enumerate(sorted(good),1))
                        and list(caps)+[-1]*(m-s)==stored,"caps not ascending canonical degrees")
                require(sorted(C)==sorted(P)==allidx[m],"invalid order")
                ords=(allidx[m],C,P)
                positions=tuple(tuple(i for i,t in enumerate(y,1) if t==1) for y in (N,cs,ps))
                require(all(y.count(0)+len(p)==m for y,p in zip((N,cs,ps),positions,strict=True)),
                        "nonbinary status")
                if s==0:
                    require(not any(positions),"no homogeneous passes")
                for j,p in enumerate(positions):
                    require(len(p)<=s and (p==caps or (all(x<=y for x,y in zip(reversed(p),reversed(caps))) and
                        all(deg[ords[j][r-1]]>=0 for r in p))),"order violates C3")
                expected_A=sorted((j for j in range(m) if deg[j]>=0),key=lambda j:(deg[j],j))
                require([t for t in C if deg[t]>=0]==expected_A,"C homogeneous order")
                if n==1:require(all(len(p)==s for p in positions),"n=1")
                factor=comb(k-1,n)
                mass=factor*m**n
                upper=dp(m,n,caps)[0]
                solved=[dp(m,n,p) for p in positions]
                fixed=runs(m,n,positions[0])
                if (q,m,n) in errors:
                    used+=strict_check(m,n,errors.pop((q,m,n)),ords,positions,[z[1] for z in solved])
                raw["inputs"]+=mass
                raw["roots"]+=1
                raw["rank_cells"]+=m
                exposed=0<s<m
                raw["exposed"]+=int(exposed)
                raw["exposed_mass"]+=mass*int(exposed)
                raw["all_budgets_tight"]+=int(caps in positions)
                raw["exposed_tight"]+=int(exposed and caps in positions)
                raw["no_heterogeneous"]+=int(not s)
                extra["all_A"]+=int(s==m)
                extra["mixed_despite_all_A"]+=int(s==m and len(positions[0])<m)
                extra["zero_group_pass"]+=int(not positions[0] and s>0)
                chain_positions=tuple(i for i,a in enumerate(C,1) if deg[a]>=0)
                require(len(chain_positions)==len(caps) and all(x<=y for x,y in zip(chain_positions,caps)),
                        "C insertion earlier than allowed")
                nonchain=chain_positions!=caps
                obstructed=positions[1]!=chain_positions
                require((not nonchain and not obstructed)==(caps in positions),"C2 equality")
                extra["nonchain"]+=int(nonchain)
                extra["C_fail_on_A"]+=int(obstructed)
                extra["chain_but_not_tight"]+=int(not nonchain and obstructed)
                extra["peel_executed"]+=int(positions[1]!=caps)
                extra["exact_all_position_witness"]+=int(caps in positions)
                extra["zero_count_certified"]+=int(len(positions[0])==m)
                vals=[]
                for i,price in enumerate(B):
                    opts=[y[0][i] for y in solved]
                    best=max(opts)
                    winner=opts.index(best)
                    gap=(upper[i]-best)*factor
                    require(gap>=0 and fixed[i]<=opts[0],"one-sided bounds")
                    if i==0:require(min(opts)==best,"free order changed")
                    if i==3:require(fixed[i]==opts[0],"fixed natural full")
                    for method,val in zip(ALL,(*opts,best,upper[i]),strict=True):
                        raw[method+"_"+price]+=factor*val
                        if exposed:extra["exposed_"+method+"_"+price]+=factor*val
                    raw["exact_"+price]+=int(not gap)
                    raw["winner_"+price+"_"+str(winner)]+=1
                    extra["fixed_"+price]+=factor*fixed[i]
                    extra["exposed_exact_"+price]+=int(exposed and not gap)
                    extra["gap_"+price]+=gap
                    extra["positive_change_"+price]+=int(best>opts[0])
                    extra["P_improves_NC_"+price]+=int(best>max(opts[:2]))
                    extra["P_add_"+price]+=factor*(best-max(opts[:2]))
                    extra["shift_extra_"+price]+=factor*(opts[0]-fixed[i])
                    vals.append(gap)
                if any(vals):
                    pre=gain(chain_positions,m,n)
                    degree_shortfall=factor*(upper[3]-pre)
                    actual_shortfall=factor*(pre-solved[1][0][3])
                    restored=factor*(max(y[0][3] for y in solved)-solved[1][0][3])
                    require(min(degree_shortfall,actual_shortfall,restored)>=0 and
                            degree_shortfall+actual_shortfall-restored==vals[-1],"source decomposition")
                    label=("both" if nonchain and obstructed else "placement" if nonchain else
                           "A_pair" if n==2 else "A_or_higher")
                    row=dict(shape=shape,seed=seed,q=q,m=m,n=n,s=s,exposed=int(exposed),
                        classification=label,domain=mass,cap_value=factor*upper[-1],
                        C_placement=degree_shortfall,C_unproved_A=actual_shortfall,
                        other_order_recovery=restored,**{"gap_"+b:z for b,z in zip(B,vals,strict=True)})
                    gaps.append(row)
                    for tag in (label,"n="+str(n),"q=m" if q==m else "q<m"):
                        dct=split[tag]
                        dct["roots"]+=1
                        for b,z in zip(B,vals,strict=True):dct[b]+=z
                    extra["lost_from_placement"]+=degree_shortfall
                    extra["lost_from_C_A"]+=actual_shortfall
                    extra["recovered_after_C"]+=restored
                    for price,cost in zip(B,vals,strict=True):
                        if cost>maximums.get(price,{}).get("gap_"+price,0):maximums[price]=row
    require(not errors and used==nfalse,"all strict failures visited")
    require(raw["inputs"]==v**k and raw["natural_full"]==old["natural"]["counts"]["joint"]
            and raw["natural_0"]==old["natural"]["counts"]["coarse_joint"],"domain discrepancy")
    require(Counter(seal["results"])==raw,"independent census differs: "+str(
        [(a,raw[a],seal["results"].get(a)) for a in raw if raw[a]!=seal["results"].get(a,0)][:6]))
    require(seal["query"][1:]==[raw["roots"],extra["zero_count_certified"],extra["peel_executed"],
                                 extra["exact_all_position_witness"]],"query audit")
    require(audit["verification"]==dict(checks=checks,positive=positive),"sample discrepancy")
    stage_times={"time_"+a:b for a,b in seal["times"].items()}
    row=dict(shape=shape,seed=seed,weights=header["weights"],payload=seal["content"],
             sample_checks=checks,sample_positive=positive,
             f0_failures=nfalse if f0digest else "",f0_digest=f0digest or "",f0_false_accept=0 if f0digest else "",
             independent_id_checks=3*nfalse if f0digest else "",
             peak_bytes=audit["peak_bytes"],archive_bytes=seal["bytes_archive"],
             storage_raw_bytes=seal["raw_size"],audit_wall_s=audit["wall_s"],process_s=stage["seconds"],
             **stage_times,**raw,**extra)
    for b in B:
        change=row["adaptive_"+b]-row["natural_"+b]
        row["gain_"+b]=change
        row["gain_pp_"+b]=100*change/raw["inputs"]
        row["achieved_tenth_"+b]=int(change*1000>=raw["inputs"])
    return dict(model=row,split=split,maximums=maximums,gaps=gaps)


def run(resume=False):
    panel=plan()
    timer=perf_counter()
    item=None
    try:
        with dynamic() as dp:
            require(small(dp)==1272,"DP initial")
            for j,item in enumerate(panel,1):
                dest=OUT/"counts"/(filekey(*item[:2])+".json")
                if not (resume and dest.exists()):save(dest,wire(census(item,dp)))
                print(j,*item[:2],round(perf_counter()-timer,2),flush=True)
        require(plan()==panel,"CHOICE changed")
    except Exception as exc:
        log=OUT/"failures.jsonl"
        log.parent.mkdir(exist_ok=True,parents=True)
        with log.open("ab") as f:f.write(wire(dict(stage="census",item=item,error=repr(exc)))+b"\n")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--resume",action="store_true")
    run(p.parse_args().resume)
