"""Independent shape checks on masks. No decision can use the post-seal oracle."""
from collections import Counter,defaultdict,deque
from struct import iter_unpack
from heapq import heappop,heappush
from math import prod
from hashlib import sha256
from time import perf_counter
from ..information import replay,weighted_fast
from ..pipeline import require,signature
from ..pairing import check
import numpy as np

POINTS=(8,32,128,512,2048,8192,32768)


def verify_volume(shape,rel,table,raw,rec):
    """For these axes, the only possible odd prime divisors are 3,5."""
    queue=defaultdict(deque)
    seen=0
    calls=0
    work=0
    def emit(i,x,y,tag):
        nonlocal calls,work
        calls+=1
        dx,dy=x.bit_count(),y.bit_count()
        work+=(dx+dy)*len(table[i])
        if not any(row&y for j,row in enumerate(rel[i]) if x>>j&1):return
        n=dx*dy
        if n==1:return
        odd=n//(n&-n)
        if tag:require(odd%15==0,"unexpected flag")
        if not tag and odd%3==0 and not (odd==3 and n>3):
            p,k=3,1
        elif odd%5==0:
            p,k=5,2
        else:
            require(odd in (1,3) and n%2==0,"unexpected odd part")
            p,k=2,1
        axis=0 if dx%p==0 else 1
        size=(dx,dy)[axis]
        require(size%p==0,"axis not divisible")
        count=size*k//p
        flag=p==5 and not tag and odd!=5
        code=tuple(t for t in range(8) if (x,y)[axis]>>t&1)
        cut=sum(1<<t for t in code[:count])
        left,right=((x,cut),(x,y^cut)) if axis else ((cut,y),(x^cut,y))
        queue[n*k//p].append((i,*left,*right,flag,tag))
    for i in range(len(rel)):emit(i,(1<<shape[0])-1,(1<<shape[1])-1,False)
    for task in iter_unpack("<IBBBB",raw):
        require(bool(queue),"nonexistent node")
        top=max(queue)
        entry=queue[top].popleft()
        if not queue[top]:del queue[top]
        require(task==entry[:5],"invalid split")
        i,x,y,X,Y=task
        emit(i,x,y,False)
        emit(i,X,Y,entry[-2])
        seen+=entry[-1]
    require(not queue and seen==rec["flagged"] and work==rec["directional_visits"] and
            calls==len(rel)+2*rec["cuts"]==rec["rechecks"],"wrong volume counters")


def grid(shape,table,rel,method,raw,rec):
    curve=replay.charge(shape,rel,raw)
    if method=="Volume":verify_volume(shape,rel,table,raw,rec)
    else:check.ordered(shape,table,method,rec,raw)
    require(len(curve)==rec["cuts"]+1 and rec["terminal"]==curve[-1] and
            sha256(curve).hexdigest()==rec["trace"],"curve")
    cost=len(curve)-1
    R=len(rel)*prod(shape)
    s=sum(mask.bit_count() for row in rel for mask in row)
    require(s==int(curve[-1]),"wrong terminal support")
    area=sum(R-int(x) for x in curve[:2*s+1])+max(0,2*s-cost)*(R-s)
    require(area==sum((int(curve[i-1])-int(curve[i]))*(2*s+1-i)
             for i in range(1,min(len(curve),2*s+1))),"exact integration")
    comparisons=0
    for b,x in enumerate(curve.tolist()):
        e=b+len(rel)-s
        if e<=0 or x==s:continue
        z=R-x
        require(z*3*s>=R*e if e<=s else z*(e+2*s)>=R*e,"base volume guarantee")
        if method=="Volume":
            # Compare with the upper envelope used in V5. The rational line
            # x/2+1/6 also covers the short range [2/3,ln(2)].
            num,den=(2*e*R,2*s+e) if 3*e<=2*s else ((3*e+s)*R,6*s)
            num=min(num,den*(R-s),den*(2*e+max(0,R-3*s)),den*e*(prod(shape)//2))
            require(19*z*den>=8*num,"V guarantee")
            comparisons+=1
    return dict(roots=len(rel),s=s,room=R-s,at_s=R-int(curve[min(cost,s)]),area=area,tests=comparisons,
          **{f"at_{b}":R-int(curve[min(b,cost)]) for b in POINTS})


def independent_envelope(rows,s):
    """By row types, directly sort marginal sizes at every breakpoint."""
    types=Counter(tuple(sorted(row)) for row in rows)
    pools={row:tuple(sum(row[:i]) for i in range(len(row))) for row in types}
    stamps=sorted({0}|{x for vals in pools.values() for x in vals})
    lines=[]
    for t in stamps:
        charges=Counter()
        base=0
        for row,k in types.items():
            seq=[max(x-t,0) for x in pools[row]]
            base+=k*seq[-1]
            for a,b in zip(seq,seq[1:]):charges[b-a]+=k
        left=s-len(rows)
        for cost in sorted(charges,reverse=True):
            amount=min(charges[cost],left)
            base-=amount*cost
            left-=amount
        lines.append((t,base))
    return lines


def rows(shape,rel,table,positions,method,raw,rec):
    a,b=shape
    live=[]
    weights=[]
    blocked=[]
    visits=0
    clock=[]
    initial=(1<<b)-1
    # The largest live symbol is a largest mass for either ordering.
    for root,rows0 in enumerate(rel):
        visits+=(a+b)*len(table[root])
        for row in rows0:
            if row:
                offset=positions[root][-1]
                weights.append([offset+1+i for i in range(b)])
                blocked.append(row)
                clock.append(len(table[root]))
    plain=method=="Uniform"
    priority=[[1]*b for _ in weights] if plain else weights
    def push(id,mask):
        x=mask.bit_length()-1
        val=sum(priority[id][i] for i in range(x) if mask>>i&1)
        heappush(live,(-val,id,mask))
    for i in range(len(blocked)):push(i,initial)
    gain=[0]
    weighted=[0]
    for i,t,flag in iter_unpack("<IBB",raw):
        require(bool(live),"no root")
        _,root,mask=heappop(live)
        visits+=mask.bit_count()*clock[root]
        bad=mask&blocked[root]
        require(root==i and t==bad.bit_length()-1 and flag==int(bad.bit_count()>1),"invalid witness")
        child=mask^(1<<t)
        if flag and child.bit_count()>1:push(root,child)
        gain.append(gain[-1]+(0 if flag else sum(priority[i][z] for z in range(b) if child>>z&1)))
        weighted.append(weighted[-1]+(0 if flag else sum(weights[i][z] for z in range(b) if child>>z&1)))
    require(not live and len(gain)==rec["cuts"]+1 and gain[-1]==rec["terminal"] and
        sha256(np.asarray(gain,dtype=np.int64)).hexdigest()==rec["trace"] and
        visits==rec["directional_visits"] and len(blocked)==rec["failed_rows"] and
        rec["initial_rows"]==a*len(rel),"incorrect schedule or accounting")
    h=len(blocked)
    s=sum(p.bit_count() for p in blocked)
    room=sum(sum(w[z] for z in range(b) if not mask>>z&1)
        for w,mask in zip(weights,blocked,strict=True))
    require(weighted[-1]==room,"incomplete weighted membership")
    tic=perf_counter()
    envelope=weighted_fast.curve(priority,s)
    solution=perf_counter()-tic
    lines=independent_envelope(priority,s)
    for e,(val,t) in enumerate(envelope):
        require((val,t)==min((z+e*y,y) for y,z in lines),"threshold")
    require(len(envelope)==h+1,"horizon")
    for i in range(s+1):
        need=envelope[min(max(0,i+h-s),h)][0]
        require(gain[min(i,len(gain)-1)]>=need,"capacity violation")
    start=max(0,s-h+1)
    def at(i):return weighted[min(i,len(weighted)-1)]
    return dict(h=h,s=s,room=room,weighted_first=at(start),weighted_s=at(s),
            weighted_end=weighted[-1],weighted_area=sum(weighted[:s+1])+max(0,s-len(weighted)+1)*room,
            guaranteed_first=envelope[min(1,h)][0],guaranteed_end=envelope[-1][0],
            checked=s+1,eval_s=solution,capacity=signature(envelope),
            **{f"at_{k}":at(k) for k in POINTS})
