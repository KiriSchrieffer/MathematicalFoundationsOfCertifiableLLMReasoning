"""Exact integer checks of I6, I7 and the dyadic worst-case path."""
from math import prod,log,e
from fractions import Fraction
from itertools import product,combinations
from collections import Counter,deque
from pathlib import Path
from hashlib import sha256
import json,argparse
import psutil
from .strategy import check
from .audit import game


def split_count(p,q,u):
    """p/q=selected proportion. No evaluation of real logs."""
    if u==1:return 1
    if p*u<q:return 1
    if 2*(q-p)*u<=q:return u
    return (2*p*u+q)//(2*q)


def potential_check():
    count=0
    low=None
    for n in range(2,105):
        for p in range(1,n):
            L=(n+p-1)//p
            for u in range(1,56):
                k=split_count(p,n,u)
                num=L*(p*u)**k*((n-p)*u)**(u-k)
                den=(k*n)**k*((u-k)*n)**(u-k)
                check(1<=k<=u and num>=den,(n,p,u,L))
                if u>=2 and (low is None or num*low[1]<den*low[0]):low=(num,den,n,p,u,k)
                count+=1
    return dict(splits=count,minimum_margin=str(Fraction(low[0],low[1])),arguments=list(low[2:]))


def product_count(r,s):
    a,b=divmod(s,r)
    return a**(a*(r-b))*(a+1)**((a+1)*b)


def sufficient_bound(N,r,s,L,b,found):
    check(found>=s and found**s*product_count(r,s)*L**b>=s**s*N**s,
          ("I6",N,r,s,L,b,found))


def expression(N,r,s,b):
    ell=0
    while r*2**ell<s:ell+=1
    t=r*(2**ell-1)
    if b<=s-r:return r*N
    if b<=t:return (s+t-b)*N//2**ell
    j,offset=divmod(b-t,s)
    return max(s,(2*s-offset)*N//2**(ell+j+1))


def optimality():
    counter=Counter()
    cases=[]
    for dims in [(2,),(3,),(5,),(8,),(16,),(2,2),(2,3),(3,3),(2,4),(4,4),(2,2,2)]:
        N=prod(dims)
        for L in (2,3,4,5):
            for r in (1,2,3):
                for s in range(r,min(6,r*N)+1):
                    if N>=16 and (s>3 or L>3):continue
                    for b in range(min(9,r*N-r+1)):
                        loss=max(game((dims,)*h,L,b,s) for h in range(1,r+1))
                        sufficient_bound(N,r,s,L,b,loss)
                        counter["Bellman"]+=1
                        if L==2 and not N&(N-1):
                            observed=expression(N,r,s,b)
                            # 4/(e ln2) < 17/8. Integer check of this weaker
                            # rational corollary is just a diagnostic.
                            check(loss<=observed and 8*observed<=17*loss,"approximation")
                            if observed>loss:cases.append((dims,r,s,b,observed,loss))
                            counter["dyadic"]+=1
                        if game.cache_info().currsize>=90000:game.cache_clear()
    witness=max(cases,key=lambda row:Fraction(row[4],row[5]))
    return dict(**dict(counter),strict=len(cases),largest_observed=witness)


def divide(shape,L,hidden,order):
    # Equal buckets always keep their original boundaries across repeated
    # peels. The occupancy choice comes from an actual hidden coordinate.
    r=len(hidden)
    root=tuple(tuple(range(a)) for a in shape)
    line=deque((i,root,0) for i in range(r) if hidden[i])
    atoms=sum(bool(x) for x in hidden)*prod(shape)
    trace=[atoms]
    while line:
        i,box,d=line.popleft()
        if d>=len(order):continue
        axis=order[d]
        width=len(box[axis])//L
        check(width>0 and width*L==len(box[axis]),"chunk")
        chunks=[box[axis][j*width:(j+1)*width] for j in range(L)]
        def occupied(opts):
            return any(t[axis] in opts and all(a in bt for a,bt in zip(t,box)) for t in hidden[i])
        def sub(opts):return (*box[:axis],opts,*box[axis+1:])
        while len(chunks)>1:
            j=next(j for j,t in enumerate(chunks) if occupied(t))
            group=chunks.pop(j)
            line.append((i,sub(group),d+1))
            rem=sum(chunks,())
            if not occupied(rem):
                atoms-=prod(map(len,sub(rem)))
                chunks=[]
            trace.append(atoms)
        if chunks:line.append((i,sub(chunks[0]),d+1))
    check(atoms==sum(map(len,hidden)),"all hidden points")
    return trace


def paths():
    counters=Counter()
    for L,dims in ((2,(8,)),(2,(4,2)),(2,(2,2,2)),(3,(3,3)),(4,(4,4)),(5,(5,))):
        N=prod(dims)
        plan=[]
        for i,x in enumerate(dims):
            while x>1:
                x//=L
                plan.append(i)
        for r in (1,2):
            points=list(product(range(r),product(*map(range,dims))))
            for s in range(r,min(r*N,4 if r*N<=20 else 3)+1):
                maximum=[0]*(s*len(plan)+1)
                for sample in combinations(points,s):
                    hidden=[[] for _ in range(r)]
                    for i,p in sample:hidden[i].append(p)
                    result=divide(dims,L,hidden,plan)
                    for b in range(len(maximum)):
                        maximum[b]=max(maximum[b],result[min(b,len(result)-1)])
                    counters["placements"]+=1
                for b,mass in enumerate(maximum):
                    if L==2:
                        check(mass==expression(N,r,s,b),("binary opponent",dims,r,s,b))
                        counters["binary_points"]+=1
                    level=0
                    while level<len(plan) and r*(L**(level+1)-1)<=b:level+=1
                    upper=r*N
                    for j in range(len(plan)+1):
                        B=r*(L**j-1)
                        if b>=B:
                            h,t=divmod(b-B,s)
                            estimate=max(s,(s*L-(L-1)*t)*N//L**(j+h+1))
                        else:
                            estimate=(s+B-b)*N//L**j
                        upper=min(upper,estimate)
                    check(mass<=upper,("layer estimate",dims,r,s,L,b,mass,upper))
                    counters["layer_points"]+=1
    return dict(counters)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--save",action="store_true")
    arg=p.parse_args()
    psutil.Process().cpu_affinity([22])
    out=dict(local=potential_check(),dp=optimality(),program=paths(),
         sha=sha256(Path(__file__).read_bytes()).hexdigest())
    print(out)
    path=Path(__file__).with_suffix(".json")
    data=json.dumps(out,sort_keys=True).encode()
    if arg.save:
        with path.open("xb") as f:f.write(data)
    else:check(path.read_bytes()==data,"receipt drift")
