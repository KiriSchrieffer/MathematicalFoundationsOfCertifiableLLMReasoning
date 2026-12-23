"""Resolve the remaining b=1 cases by checking every possible globally isolated symbol."""
import argparse
import sys
from source import *
from layout import stream,unpack
from bounded import witness
from directions import check_sources,kernel


def ambiguous(e):
    _,flags=unpack(e)
    for q,data in stream(e):
        for m in range(max(q,1),e.v):
            for n in range(3,e.k-int(m>q)):
                cell=data[m,n,:m]
                if cell[-1,2] or cell[-1,4] or cell[-1,6] or flags[1,q,m,n,m]>=3:continue
                d,cap,N,C,c,P,p=cell.T.tolist()
                u=tuple(k for k in cap if k>0)
                if not u or u[-1]!=m or len(u)==m:continue
                choices=[tuple(i+1 for i,x in enumerate(seq) if x) for seq in (N,c,p)]
                best=max((witness(m,n,z)[0] for z in choices),key=lambda d:d[0])
                if best[0]!=witness(m,n,u)[0][0] or len(best[1])!=len(u) or best[1][-1]==m:continue
                eligible=[j for j,v in enumerate(d) if v==m-len(u)]
                require(eligible,"missing high-degree singleton")
                yield q,m,n,eligible


def check_root(q,m,n,letters,t,z):
    a,b,ca,eb,interval=t.parts
    loss={}
    active=set(letters)
    for j in range(t.v):
        if j==m:continue
        if not active:break
        alpha=int(a[q,m,j])-int(ca[q,m,j])
        def cost(i,tok):
            fixed=(alpha*int(interval[i,int(alpha<0)]))>>44
            v=fixed+int(b[m,i,tok,j])-int(eb[m,i,tok,j])
            return (v*int(z[m,i,tok,int(v<0)]))>>44
        base=cost(t.k-1,q)
        high=[cost(i,m) for i in range(t.k-1)]
        base+=sum(high)
        best=[min((cost(i,u)-high[i],u) for u in range(m)) for i in range(t.k-1)]
        ordering=sorted(range(t.k-1),key=best.__getitem__)
        if base+sum(best[i][0] for i in ordering[:n])>=16:continue
        finished=[]
        for v in sorted(active):
            # Explicitly place a compulsory v at each possible position; choose
            # all other low slots from independent minima with no order restrictions.
            price,path=None,None
            for i in range(t.k-1):
                line=[m]*(t.k-1)
                line[i]=v
                current=base+cost(i,v)-high[i]
                free=n-1
                for r in ordering:
                    if i==r:continue
                    if not free:break
                    current+=best[r][0]
                    line[r]=best[r][1]
                    free-=1
                if price is None or current<price:
                    price,path=current,line
            if price<16:
                low={x for x in path if x<m}
                require(v in low and len(low)>=3 and sum(cost(i,x) for i,x in
                         enumerate(path+[q]))==price,"high-order witness")
                finished.append(v)
                loss[v]=dict(rival=j,assignment=path+[q],lower_ticks44=price)
        active.difference_update(finished)
    return dict(q=q,m=m,n=n,possible=letters,blocked=loss,isolated=sorted(active),
                universal_at_one=not active)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cpu",required=True,type=int)
    ap.add_argument("--parts",type=int,default=1)
    ap.add_argument("--shard",type=int,default=0)
    args=ap.parse_args()
    check_cpu(args.cpu)
    check_sources()
    sys.path.insert(0,str(HERE.parents[4]))
    from experiments.fp_certification.phase3e2.scale import engine
    pending=[]
    for job in jobs():
        item=json.loads(read(HERE/"bounded"/(name(job)+".json")))
        count=item["by_cut"]["1"].get("unknown",0)
        if count:pending.append((job,count))
    with kernel(engine) as lib:
        for index,(job,count) in enumerate(pending):
            if index%args.parts!=args.shard:continue
            e=Evidence(job)
            roots=list(ambiguous(e))
            require(len(roots)==count,"unresolved-root identity")
            t=engine.prepare(lib,e.w)
            records=[]
            for q,m,n,letters in roots:
                z=engine.enclosure(lib,t,q)
                records.append(check_root(q,m,n,letters,t,z))
            output(HERE/"isolated"/(name(job)+".json"),
                   wire(dict(model=name(job),weight=e.identity,roots=records)))
            print(name(job),count,sum(int(x["universal_at_one"]) for x in records),flush=True)
            del t,e
            check_cpu(args.cpu)


if __name__=="__main__":main()
