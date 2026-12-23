"""Independent C1, C2, C3 and input-level dominance check on sealed rank words."""
from source import *
from layout import unpack,stream,widths,nonpositive,rank_hits,CHOICES,PRICES
from position import solver,reorder,dominance,overlap
from collections import defaultdict
from math import comb
import argparse

ARMS=(*CHOICES,"mechanism")
ALL=(*CHOICES,"adaptive","upper")


def run(job,dp):
    e=Evidence(job)
    k,v=e.k,e.v
    base,flags=unpack(e)
    f0,truth=nonpositive(e)
    computed=Counter()
    checks=Counter()
    totals={b:Counter() for b in PRICES}
    evidence={}
    natural=[list(range(m)) for m in range(v)]
    idx=[tuple(range(1,m+1)) for m in range(v)]
    for q,items in stream(e):
        for m in range(q,v):
            zero=int(items[m,0,0,2])
            require(zero in (0,1),"zero cell")
            computed["inputs"]+=1
            computed["empty_accepted"]+=zero
            for arm in ALL:
                for price in PRICES:computed[arm+"_"+price]+=zero
            if (q,m,0) in f0:
                require(not zero,"zero acceptance")
                checks["members"]+=len(f0.pop((q,m,0)))
            if m==0:continue
            mechanism=base[1,q,m,:m].tolist()
            for n in range(1,k-int(q<m)):
                deg,stored,N,C,statusC,P,statusP=items[m,n,:m].T.tolist()
                raw=sorted(x for x in deg if x>=0)
                s=len(raw)
                u=tuple(t+d for t,d in enumerate(raw,1))
                require(all(-1<=r<=m-s for r in deg) and list(u)+[-1]*(m-s)==stored,"ascending u")
                orders=(natural[m],C,P,mechanism)
                labels=(N,statusC,statusP,[int(z>=3) for z in flags[1,q,m,n,1:m+1]])
                require(sorted(C)==sorted(P)==natural[m],"unbound permutation")
                mass=comb(k-1,n)*m**n
                scale=comb(k-1,n)
                exposed=0<s<m
                informative=exposed and n>=2
                computed["inputs"]+=mass
                computed["roots"]+=1
                computed["rank_cells"]+=m
                computed["exposed"]+=int(exposed)
                computed["exposed_mass"]+=mass*int(exposed)
                computed["no_heterogeneous"]+=int(not s)
                checks["informative"]+=int(informative)
                checks["informative_mass"]+=mass*int(informative)
                checks["n1_exposed"]+=int(exposed and n==1)
                word=f0.pop((q,m,n),None)
                if word is not None:checks["members"]+=len(word)
                # Uniform roots retain all or no words for every order, including all C3 movements.
                if s==0 or (s==m and N.count(1)==m):
                    all_good=bool(s)
                    require(all(z.count(int(all_good))==m for z in labels),"extremal status")
                    require(not all_good or word is None,"failure in a full root")
                    computed["all_budgets_tight"]+=1
                    checks["root_all"]+=int(all_good)
                    checks["trivial_dominance"]+=1
                    for price in PRICES:
                        for a in ALL:computed[a+"_"+price]+=int(all_good)*mass
                        computed["exact_"+price]+=1
                        computed["winner_"+price+"_0"]+=1
                        totals[price]["upper_and_contains"]+=1
                        totals[price]["contains"]+=1
                        totals[price]["preserves_N"]+=1
                        totals[price]["mechanism_mass"]+=int(all_good)*mass
                    continue
                positive=tuple(tuple(i+1 for i,b in enumerate(bits) if b==1) for bits in labels)
                require(all(len(z)+bits.count(0)==m for z,bits in zip(positive,labels,strict=True)),
                        "bad status")
                require(all(len(p)<=s and all(x<=y for x,y in zip(reversed(p),reversed(u)))
                    and all(deg[pi[x-1]]>=0 for x in p)
                    for pi,p in zip(orders,positive,strict=True)),"ineligible label or late rank")
                A=sorted((x for x in range(m) if deg[x]>=0),key=lambda x:(deg[x],x))
                require([x for x in C if deg[x]>=0]==A,"C order")
                cpos=tuple(i+1 for i,x in enumerate(C) if deg[x]>=0)
                chain=(cpos==u)
                tight=(positive[1]==u)
                require(tight==(u in positive),"unexpected C2 attainment")
                if n==1:require(all(len(a)==s for a in positive),"single low slot")
                computed["all_budgets_tight"]+=int(tight)
                computed["exposed_tight"]+=int(exposed and tight)
                checks["informative_tight"]+=int(informative and tight)
                checks["placement_not_chain"]+=int(not chain)
                checks["chain_but_incomplete"]+=int(chain and not tight)
                checks["mixed_all_A"]+=int(s==m)
                checks["peel_requests"]+=int(not tight)
                plans=[dp(m,n,p) for p in positive]
                upper,_=dp(m,n,u)
                for l,price in enumerate(PRICES):
                    score=[x[0][l]*scale for x in plans]
                    winner=max(range(3),key=score.__getitem__)
                    top=score[winner]
                    ceil=upper[l]*scale
                    require(max(score)<=ceil,"upper bound violated")
                    hit=top==ceil
                    if l==3:require(hit==tight,"C1 count witness")
                    z=totals[price]
                    for a,b in zip(ALL,[*score[:3],top,ceil],strict=True):
                        computed[a+"_"+price]+=b
                        if informative:z[a+"_informative"]+=b
                    computed["exact_"+price]+=int(hit)
                    computed["winner_"+price+"_"+str(winner)]+=1
                    z["mechanism_mass"]+=score[-1]
                    z["tight_exposed"]+=int(hit and exposed)
                    z["tight_informative"]+=int(hit and informative)
                    z["n1_tight"]+=int(hit and n==1 and exposed)
                    z["nontrivial_gain"]+=(top-score[0])*int(informative)
                    z["gain_M"]+=max(0,score[-1]-top)
                    z["gap_placement"]+=(ceil-top)*int(not chain)
                    z["gap_chain_incomplete"]+=(ceil-top)*int(chain)
                    z["gap_full_A"]+=(ceil-top)*int(s==m)
                    z["improves"]+=int(top>score[0])
                    z["roots_with_search"]+=1
                    selected=[]
                    for a,(order,p,plan) in enumerate(zip(orders,positive,plans,strict=True)):
                        target=plan[1][l]
                        moved=reorder(order,p,target)
                        if word is not None and target:
                            rank_hits(word,moved,target,m,n)
                        selected.append((moved,target))
                    universal=True
                    baseline_kept=True
                    eligible=[]
                    for j,(method,alternative) in enumerate(zip(ARMS,selected,strict=True)):
                        case=None if j==winner or not alternative[1] else dominance(*selected[winner],alternative,n)
                        if case is not None:
                            universal=False
                            if j==0:baseline_kept=False
                            z["omits_"+method]+=1
                            if hit:z["upper_omits_"+method]+=1
                            if hit and informative:z["info_upper_omits_"+method]+=1
                            tag=price+"_"+method+("_equal" if hit else "_open")
                            if tag not in evidence:
                                witnesses=[case[-1]]*(n-len(case))+case
                                tokens=witnesses+[m]*(k-1-n)+[q]
                                require(max(tokens)==m and len(tokens)==k,"input construction")
                                verdict=[]
                                for perm,labels0 in selected:
                                    rank=max(perm.index(a)+1 for a in case)
                                    verdict.append(int(rank in labels0))
                                require(verdict[j] and not verdict[winner],"signature witness")
                                evidence[tag]=dict(q=q,m=m,n=n,x=tokens,payload=list(case),budget=price,
                                    winner=ARMS[winner],omitted=method,upper_hit=hit,counts=score,
                                    certificates=verdict,cap=ceil)
                        if j==0 and case is not None:
                            count=overlap(selected[0],selected[winner],n)*scale
                            require(0<=count<score[0] and count<=top,"overlap witness")
                            z["lost_N"]+=score[0]-count
                            z["added_N"]+=top-count
                            retained=max(score[i] for i in range(3)
                                         if not dominance(*selected[i],selected[0],n))
                            z["retained_gain_N"]+=retained-score[0]
                    if baseline_kept:
                        z["added_N"]+=top-score[0]
                        z["retained_gain_N"]+=top-score[0]
                    z["contains"]+=int(universal)
                    z["upper_and_contains"]+=int(universal and hit)
                    z["upper_and_omits"]+=int((not universal) and hit)
                    z["upper_and_omits_informative"]+=int((not universal) and hit and informative)
                    z["preserves_N"]+=int(baseline_kept)
                    if l==3 and hit:require(universal,"D2 failure on full attained root")
    require(not f0 and checks["members"]==(truth["failed"] if truth else 0),"unvisited failure")
    for price,z in totals.items():
        require(z["added_N"]-z["lost_N"]==computed["adaptive_"+price]-computed["natural_"+price],
                "input inclusion mass")
        require(z["upper_and_contains"]+z["upper_and_omits"]==computed["exact_"+price],
                "upper-support count")
    expected=Counter(e.order["results"])
    require(expected==computed,"original order totals "+str({k:(expected[k],computed[k])
              for k in set(expected)|set(computed) if expected[k]!=computed[k]}))
    require(e.order["query"][1:]==[computed["roots"],checks["root_all"],checks["peel_requests"],
            computed["all_budgets_tight"]],"submitted queries")
    require(checks["informative"]+checks["n1_exposed"]==computed["exposed"],"nontrivial counts")
    return dict(model=name(job),weights=e.identity,job=job["audit"],counts=computed,checks=checks,
                dominance=totals,examples=evidence)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cpu",required=True,type=int)
    ap.add_argument("--only",nargs="+")
    ap.add_argument("--shard",type=int,default=0)
    ap.add_argument("--parts",type=int,default=1)
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    check_cpu(args.cpu)
    with solver() as dp:
        for i,job in enumerate(jobs()):
            if i%args.parts!=args.shard:continue
            tag=name(job)
            if args.only and tag not in args.only:continue
            target=HERE/"orders"/(tag+".json")
            if args.resume and target.exists():continue
            check_cpu(args.cpu)
            try:output(target,wire(run(job,dp)))
            except Exception as exc:
                report_failure("orders",tag,exc)
                raise
            if (i//args.parts)%6==0 or args.only:print(tag,i+1,flush=True)


if __name__=="__main__":main()
