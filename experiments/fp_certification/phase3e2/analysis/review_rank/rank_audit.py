"""Independent SCALE counts, global fees and short-domain group accounting."""
from source import *
from layout import unpack,stream,widths,nonpositive,rank_hits,BASE,CHOICES,METHODS
import argparse
from math import comb
from itertools import accumulate
from collections import defaultdict
import numpy as np


def cost_curves(free,one,two,summary):
    """Optimize independently for every global budget by concavity in the double count."""
    one.sort(reverse=True)
    two.sort(reverse=True)
    u=list(accumulate(one,initial=0))
    z=list(accumulate(two,initial=0))
    total=len(one)+2*len(two)
    require(total==summary["cut_count"] and free==summary["free"],"cost binding")
    for key in ("optimal","odd","even"):
        require(len(summary[key])==total+1 and summary[key][0]==0,"curve length")
    for budget in range(total+1):
        def value(j):return u[min(len(one),budget-2*j)]+z[j]
        lo,hi=0,min(len(two),budget//2)
        while lo<hi:
            mid=(lo+hi)//2
            if value(mid)<=value(mid+1):lo=mid+1
            else:hi=mid
        best=value(lo)
        require(best==summary["optimal"][budget],"global optimum")
        for bit,key in enumerate(("even","odd")):
            row=summary[key]
            if budget%2==bit:require(row[budget]==best,"parity budget")
            require((row[budget-1] if budget else 0)<=row[budget]<=best,"sequence monotonicity")
            require(row[budget]>=(summary["optimal"][budget-1] if budget else 0),"parity lag")
    return total+1


class Rank:
    def __init__(self):
        self.raw=Counter()
        self.one=[]
        self.two=[]
        self.flags=Counter()
        self.free_groups=0
        self.gains=Counter()

    def add(self,m,n,k,base,cell):
        size=widths(m,k,n)
        mass=comb(k-1,n)*m**n
        d=self.raw
        d["coarse_cells"]+=1
        d["inputs"]+=mass
        d["fine_cells"]+=len(cell)
        require(1<=base<=4 and min(cell)>=1 and max(cell)<=4 and
                (base>=3)==(min(cell)>=3) and (base>=2)==(min(cell)>=2) and
                (base<4 or min(cell)==4),"S1 rank/coarse relation")
        hits=tuple(i+1 for i,x in enumerate(cell) if x>=3)
        for key,cut in (("signal",2),("joint",3),("separate",4)):
            d["coarse_"+key]+=mass*int(base>=cut)
            d[key]+=mass if min(cell)>=cut else sum(t for t,x in zip(size,cell,strict=True) if x>=cut)
        if base==3:self.flags["root_flips"]+=1
        if n:
            self.flags["ranks_flips"]+=cell.count(3)
            self.flags["ranks_real"]+=m
        for j,z in enumerate(cell):
            if z==3:
                self.gains["fine_atoms"]+=size[j]
                self.gains["fine_groups"]+=1
                self.gains["multi_groups"]+=int(size[j]>1)
                self.gains["multi_atoms"]+=size[j]*int(size[j]>1)
        if base>=3:
            self.free_groups+=1
            d["prefix"]+=mass
        elif hits:
            i=0
            while i<len(cell):
                if cell[i]<3:
                    i+=1
                    continue
                j=i+1
                while j<len(cell) and cell[j]>=3:j+=1
                weight=sum(size[i:j])
                if i==0:d["prefix"]+=weight
                if i==0 or j==len(cell):self.one.append(weight)
                else:self.two.append(weight)
                i=j
        return hits

    def finish(self,record,budget):
        d=self.raw
        d.update(full_cost=len(self.one)+2*len(self.two),cost1=len(self.one),cost2=len(self.two),
                 unlocked=sum(self.one)+sum(self.two),joint_gain=d["joint"]-d["separate"],
                 interior_gain=d["joint"]-d["prefix"])
        require(d["coarse_joint"]+d["unlocked"]==d["joint"] and d["joint_gain"]==self.gains["fine_atoms"],
                "run count or F3 loss")
        self.flags["root_real"]=d["coarse_cells"]
        profile=record["lower_bound_profile"]
        for name in ("root_flips","root_real","ranks_flips","ranks_real"):
            require(profile[name]==self.flags[name],"profile "+name)
        require(d==Counter(record["counts"]),"rank counts "+str([(i,d[i],record["counts"].get(i))
                for i in set(d)|set(record["counts"]) if d[i]!=record["counts"].get(i,0)][:5]))
        require([budget["counts"].get(str(j),0) for j in range(3)]==
                [self.free_groups,len(self.one),len(self.two)],"eligible runs")
        n=cost_curves(d["coarse_joint"],self.one,self.two,budget)
        return dict(census=dict(d),flags=self.flags,changes=self.gains,global_points=n)


def independent_sample(items,f_q,q,metadata,selected):
    totals=Counter()
    for kind,x,natural,mechanism,j,gap,prior in metadata:
        m=max(x)
        low=[t for t in x[:-1] if t<m]
        n=len(low)
        natural_pos=max(low)+1 if n else 0
        alt=selected[m,n][0]
        mech_pos=max(alt.index(z) for z in low)+1 if n else 0
        require(int(f_q[0,m,n,natural_pos])==natural and int(f_q[1,m,n,mech_pos])==mechanism,
                "sample scale position")
        choices=[]
        for col in (2,4,6):
            if not n:r=0
            elif col==2:r=natural_pos-1
            else:
                perm=items[m,n,:m,col-1].tolist()
                r=max(perm.index(z) for z in low)
            choices.append(int(items[m,n,r,col]))
        choices.append(choices[selected[m,n][1]])
        require(prior==choices,"sampled order bits "+str((prior,choices)))
        require(not any(choices+[int(mechanism>=3)]) or gap>0,"negative accepted sample")
        for arm,bit in zip(("natural","chain","peel","adaptive","mechanism"),
                           choices+[int(mechanism>=3)],strict=True):
            totals[kind+"_"+arm]+=bit
        totals[kind+"_N_F3"]+=int(natural==4)
        totals[kind+"_M_F3"]+=int(mechanism==4)
        totals[kind]+=1
    return totals


def verify(job):
    e=Evidence(job)
    k,v=e.k,e.v
    f0,truth=nonpositive(e)
    cuts=json.loads(gzip.decompress(e.get("rank/cuts.json.gz")))
    order,flags=unpack(e)
    engines=[Rank(),Rank()]
    totals=Counter()
    yes=Counter()
    accepting=Counter()
    dirty_mass=Counter()
    winner_counts=Counter()
    records=defaultdict(list)
    samples=Counter()
    for r in e.samples["rows"]:records[r[1][-1]].append(r)
    indices=[list(range(m)) for m in range(v)]
    for q,payload in stream(e):
        require(not flags[:,q,:q].any(),"unused q")
        seen={}
        for m in range(q,v):
            perm=order[1,q,m,:m].tolist()
            require(order[0,q,m,:m].tolist()==indices[m] and sorted(perm)==indices[m],"ordered labels")
            last=(k-1-int(q<m)) if m else 0
            require(not flags[:,q,m,last+1:].any() and not flags[:,q,m,0,1:].any()
                    and not flags[:,q,m,:,m+1:].any(),"unused rank cells")
            for n in range(0,last+1):
                natural=flags[0,q,m,n,:m+1 if n else 1].tolist()
                mech=flags[1,q,m,n,:m+1 if n else 1].tolist()
                require(natural[0]==mech[0],"coarse result depends on order")
                nx=engines[0].add(m,n,k,natural[0],natural[1:] if n else natural)
                mx=engines[1].add(m,n,k,mech[0],mech[1:] if n else mech)
                if n==0:
                    first=int(natural[0]>=3)
                    require(all(int(payload[m,0,0,j])==first for j in (2,4,6)),"empty cell")
                    if truth:
                        for arm in METHODS:
                            yes[arm]+=first
                            accepting[arm]+=first
                        if (q,m,n) in f0:
                            group=f0.pop((q,m,n))
                            require(len(group)==1 and not first,"empty label collision")
                            for arm in METHODS:dirty_mass[arm]+=1
                            totals["mapped"]+=1
                    seen[m,n]=(perm,0)
                    continue
                entries=payload[m,n,:m,:].T.tolist()
                for j in (3,5):require(sorted(entries[j])==indices[m],"order permutation")
                positions=[tuple(t+1 for t,z in enumerate(entries[c]) if z==1) for c in (2,4,6)]
                require(positions[0]==nx,"rank/candidate consistency")
                weights=widths(m,k,n)
                values=[sum(weights[r-1] for r in p) for p in positions]
                selected=values.index(max(values))
                seen[m,n]=(perm,selected)
                winner_counts[str(selected)]+=1
                if truth:
                    group=f0.pop((q,m,n),None)
                    orders=[indices[m],entries[3],entries[5]]
                    for arm,p,permutation in zip(METHODS,positions+[positions[selected],mx],
                            orders+[orders[selected],perm],strict=True):
                        yes[arm]+=sum(weights[z-1] for z in p)
                        accepting[arm]+=len(p)
                        if group is not None:
                            hit=rank_hits(group,permutation,p,m,n)
                            dirty_mass[arm]+=sum(weights[z] for z in hit)
                    if group is not None:totals["mapped"]+=len(group)
        samples.update(independent_sample(payload,flags[:,q],q,records[q],seen))
    require(not f0,"unused F0 errors")
    data={key:engine.finish(e.rank[key],curve)
          for key,engine,curve in zip(BASE,engines,cuts,strict=True)}
    require(totals["mapped"]==(truth["failed"] if truth else 0),"missed member")
    require(samples["uniform"]==256 and
            all(samples["uniform_"+a]==v0 for a,v0 in e.audit["ranks"]["rank_arms"].items()),
            "uniform candidates")
    if truth:
        old=e.audit["ranks"]["full"]
        require(old["strict"]==truth["strict"] and old["failed"]==truth["failed"] and
                not old["false_accept"] and Counter(old["winners"])==winner_counts,"F0 aggregate")
        mixed={k:dirty_mass[k]-truth["failed"] for k in METHODS}
        pure={k:e.domain-yes[k]-dirty_mass[k] for k in METHODS}
        require(min(mixed.values())>=0 and min(pure.values())>=0,"false/mixed/pure census")
        for key,z in (("mixed",mixed),("pure",pure),("accepted",yes),("accepting_groups",accepting)):
            require(dict(z)==old[key],"short "+key+" "+str([dict(z),old[key]]))
        truth.update(mixed=mixed,pure=pure,accepted=yes,accepting_groups=accepting,wrong_accept=0)
    return dict(model=name(job),weights=e.identity,job=job["audit"],scale=data,truth=truth,
                sample=samples,winner_counts=winner_counts)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--only",nargs="+")
    opts=p.parse_args()
    check_cpu(opts.cpu)
    for i,j in enumerate(jobs()):
        tag=name(j)
        if opts.only and tag not in opts.only:continue
        check_cpu(opts.cpu)
        target=HERE/"rank"/(tag+".json")
        if opts.resume and target.exists():continue
        try:output(target,wire(verify(j)))
        except Exception as exc:
            report_failure("rank",tag,exc)
            raise
        if i%8==0 or opts.only:print(tag,i+1,flush=True)


if __name__=="__main__":main()
