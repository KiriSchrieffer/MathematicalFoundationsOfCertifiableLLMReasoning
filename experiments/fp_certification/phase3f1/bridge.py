"""Rebuild the entire cohort's absolute full-budget-vector curves from raw replay.

The set of residual roots is rediscovered before comparing the original
lists. Absolute values are for a uniform cap b per root. Arbitrary per-root
budget envelopes are accumulated separately. No full labels used here.
"""
from .panel import checker,machine,one,np
from .base import need,receipt,records,OUT
from .language import atoms,losses,dominates
import psutil,json,argparse
from collections import Counter
from math import comb
from concurrent.futures import ProcessPoolExecutor


def labels(mask):return [z.bit_length() for z in atoms(mask)]


def upper_position(row,m):
    A=(1<<m)-1
    points=[]
    # Test the diagonal even if the mask happens to be a single off-diagonal bit.
    for i,t in enumerate(row):
        x=t[0]+(t[1]<<64)
        need(x>>m==0,"off-domain mask")
        if (x>>i)&1:
            need(x==(1<<i),"pure type")
            A^=1<<i
        else:points.append(x)
    need(not any(x&A for x in points),"unproved mixed type")
    flags=0
    for j,x in enumerate(sorted(z.bit_count() for z in points)):
        r=m-j-x
        need(1<=r<=m,"upper rank")
        flags|=1<<(r-1)
    return flags


class Collector:
    def __init__(self,shape):
        self.k,self.v=map(int,shape.split("-"))
        self.tally=Counter()
        self.same=Counter()
        self.open=[]
        self.charge=0

    def add(self,q,orders,masks):
        k,v=self.k,self.v
        # Pack rank bits for fast comparison. Padding is never charged.
        a=np.packbits(orders[:,:,:,2::2]==1,axis=2,bitorder="little")
        p=np.ascontiguousarray(a.transpose(0,1,3,2)).view("<u8").tolist()
        tags=masks[:,:,v,0].tolist()
        for m in range(q,v):
            tags0=tags[m][0]
            z=int(orders[m,0,0,2])
            need(0<=z+tags0<=1,"contradictory singleton")
            self.tally["n0"]+=1
            self.tally["n0_refused"]+=1-z
            self.tally["n0_too_wide"]+=1-z-tags0
            self.charge+=1
            if m==0:continue
            allpos=(1<<m)-1
            for n in range(1,k-int(q!=m)):
                self.tally["n_positive"]+=1
                self.charge+=m**n*comb(k-1,n)
                bits=[(a[0]+((a[1]<<64) if v==128 else 0))&allpos for a in p[m][n]]
                flag=tags[m][n]
                u=upper_position(masks[m,n,:m].tolist(),m) if flag else allpos
                if u!=allpos:
                    need(all(dominates(u,word) for word in set(bits)),"position relaxation")
                equal=(u in bits or (n==1 and u.bit_count()==max(z.bit_count() for z in bits)))
                if equal:
                    need(not flag or u!=allpos,"whole obstruction")
                    self.tally["tight"]+=1
                    if u!=allpos:self.same[m,n,u]+=1
                else:
                    self.open.append([q,m,n,flag,u,*bits])
        self.tally["queries"]+=1

    def finish(self,report):
        k,v=self.k,self.v
        seed=report["seed"]
        need(self.charge==v**k and self.tally["queries"]==v,"root mass")
        ref=records(f"profiles/{seed}.gz")
        serialized=[[q,m,n,flag,labels(u),*map(labels,ps)] for q,m,n,flag,u,*ps in self.open]
        need(serialized==ref["roots"] and self.tally["n0_too_wide"]==ref["n0"],"recomputed residuals")
        def lost(m,n,word):
            return losses(m,n,tuple(labels(((1<<m)-1)^word)))
        def add(target,t,mult):
            for j in range(v-1):target[j]+=mult*t[min(len(t)-1,j)]
        common=[self.tally["n0_refused"]]*(v-1)
        for (m,n,p),quantity in self.same.items():
            add(common,lost(m,n,p),quantity*comb(k-1,n))
        missed=common[:]
        extra=int(self.tally["n0_too_wide"])
        outside=[x-extra for x in common]
        for q,m,n,flag,u,*ps in self.open:
            fair=list(lost(m,n,u))
            if flag:fair[0]=m**n
            quote=list(map(min,*(lost(m,n,z) for z in ps)))
            drop=[a-b for a,b in zip(quote,fair,strict=True)]
            need(min(drop)>=0 and drop[-1]>0,"invalid sandwich")
            mult=comb(k-1,n)
            add(missed,quote,mult)
            add(outside,fair,mult)
            extra+=mult*max(drop)
        lo=[v**k-x for x in missed]
        hi=[v**k-x for x in outside]
        need(lo==sorted(lo) and hi==sorted(hi) and 0<=lo[0]<=hi[0] and
             hi[-1]<=v**k and extra>=max(y-x for x,y in zip(lo,hi)),"budgets")
        self.tally["gaps"]=len(self.open)
        return dict(seed=seed,shape=report["shape"],facts=dict(self.tally),lower=lo,upper=hi,
                    arbitrary_budget_gap=extra)


def job(args):
    batch,i=args
    proc=psutil.Process()
    cores=proc.cpu_affinity()
    proc.cpu_affinity([cores[i*2%len(cores)]])
    output=[]
    with machine() as raw,checker() as lib:
        for e in batch:
            c=Collector(e["shape"])
            record=one(lib,raw,e,c.add)
            output.append((record,c.finish(record)))
            if len(output)%5==0:print(i,len(output),e["seed"],flush=True)
    return output


def run(save,workers,sample):
    inputs=records("bracket/models.csv")
    old={int(r["seed"]):r for r in inputs}
    if sample:inputs=[z for z in inputs if int(z["seed"]) in sample]
    need(inputs and not (save and sample),"roster")
    if workers==1:allrows=job((inputs,0))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            allrows=[t for p in pool.map(job,[(inputs[i::workers],i) for i in range(workers)]) for t in p]
    allrows.sort(key=lambda p:p[1]["seed"])
    by={r["seed"]:r for r in json.loads((OUT/"panel.json").read_bytes())["models"]}
    before={int(r["seed"]):r for r in records("all_budgets/models.csv")}
    uniform={int(r["seed"]):r["uniform_gaps"] for r in records("all_budgets/uniform.json")}
    totals=Counter()
    for r,c in allrows:
        key=r["seed"]
        need(r==by[key],"signed rerun")
        lo,hi=c["lower"],c["upper"]
        for i,j in enumerate(("0","1","2","full")):
            z=-1 if i==3 else i
            need(lo[z]==int(old[key]["primal_"+j]) and hi[z]==int(old[key]["outer_upper_"+j]),"endpoint")
        need([y-x for x,y in zip(lo,hi,strict=True)]==uniform[key] and
             c["arbitrary_budget_gap"]==int(before[key]["epsilon"]),"envelope")
        totals.update(c["facts"])
    print(totals)
    if not sample:
        need(len(allrows)==208,"incomplete reconstruction")
        receipt("bridge.json",dict(summary=dict(totals),models=[a for _,a in allrows]),save)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4,choices=range(1,9))
    p.add_argument("--sample",nargs="+",type=int)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    run(args.save,args.workers,args.sample)
