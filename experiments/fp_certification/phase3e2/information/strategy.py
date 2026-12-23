"""Minimax values and executable strategies. No model labels are imported."""
from collections import deque
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import prod


def check(z,reason):
    if not z:raise ValueError(reason)


def limits(shape,L):
    check(type(L) is int and L>=2 and all(type(x) is int and x>=1 for x in shape),"invalid dimension")
    result=[]
    for n in shape:
        d=0
        while n>1:
            d+=1
            n=(n+L-1)//L
        result.append(d)
    return tuple(result)


def sequence(n,L):
    res=[n]
    while n>1:
        n=(n+L-1)//L
        res.append(n)
    return res


def optimal(shape,L):
    """I1. For every single-point budget return volume and a realizing schedule."""
    limits(shape,L)
    best=[(1,())]
    for i,n in enumerate(shape):
        curve=sequence(n,L)
        nxt=[None]*(len(best)+len(curve)-1)
        for p,(v,word) in enumerate(best):
            for j,x in enumerate(curve):
                cand=v*x,word+(i,)*j
                if nxt[p+j] is None or cand<nxt[p+j]:nxt[p+j]=cand
        best=nxt
    return best


def volume_curve(shape,L,plan):
    v=prod(shape)
    values=[v]
    dims=list(shape)
    for i in plan:
        check(dims[i]>1,"saturated step")
        b=(dims[i]+L-1)//L
        v=(v//dims[i])*b
        dims[i]=b
        values.append(v)
    return values


def value(values,s,b):
    check(type(b) is int and b>=0 and type(s) is int and s>=0,"parameter range")
    if not s:return 0
    j,t=divmod(b,s)
    if j>=len(values)-1:return s*values[-1]
    return (s-t)*values[j]+t*values[j+1]


def anytime(shape,L,repair=True):
    """Greedy reductions, with a single critical-size exception for L>=3."""
    lengths=list(shape)
    path=[]
    for _ in range(sum(limits(shape,L))):
        gains=[(Fraction((a+L-1)//L,a),i) for i,a in enumerate(lengths) if a>1]
        ratio,i=min(gains)
        critical=L*L-L+1
        if repair and L>=3 and ratio>Fraction(L+1,L*L+1) and critical in lengths:
            i=lengths.index(critical)
        lengths[i]=(lengths[i]+L-1)//L
        path.append(i)
    return tuple(path)


def floor_ratio(values,best):
    n=best[0]
    return min((Fraction(n-v,n-b) for v,b in zip(values,best,strict=True) if n>b),
               default=Fraction(1))


def bottleneck(shape,L):
    """Optimal deterministic schedule for all possible stopping positions, I3."""
    cap=limits(shape,L)
    axes=[sequence(n,L) for n in shape]
    volume=prod(shape)
    best=[u[0] for u in optimal(shape,L)]
    dp={}
    for k in product(*(range(n+1) for n in cap)):
        j=sum(k)
        if not j:
            dp[k]=Fraction(1),()
            continue
        size=prod(row[l] for row,l in zip(axes,k,strict=True))
        score=Fraction(volume-size,volume-best[j])
        options=[]
        for i,x in enumerate(k):
            if x:
                previous=k[:i]+(x-1,)+k[i+1:]
                val,path=dp[previous]
                options.append((min(score,val),path+(i,)))
        dp[k]=max(options)
    return dp[cap]


def _sizes(n,L):
    """Unordered bucket sizes, for the private-randomness DP only."""
    def tails(z,lo,extra):
        if z>=lo:yield (z,)
        if extra>1:
            for x in range(lo,z//2+1):
                for t in tails(z-x,x,extra-1):yield (x,)+t
    for s in tails(n,1,L):
        if len(s)>1:yield s


@lru_cache(None)
def square_sum(shape,L,b):
    N=prod(shape)
    if not b or N==1:return N*N,()
    best=(N*N,())
    for i,n in enumerate(shape):
        for partition in _sizes(n,L):
            val=0
            for s in partition:
                child=shape[:i]+(s,)+shape[i+1:]
                val+=square_sum(tuple(sorted(child)),L,b-1)[0]
            best=min(best,(val,(i,partition)))
    return best


def equal_groups(row,L):
    n=len(row)
    m=min(n,L)
    q,r=divmod(n,m)
    start=0
    blocks=[]
    for j in range(m):
        end=start+q+(j<r)
        blocks.append(row[start:end])
        start=end
    return blocks


def split(box,i,values):
    return box[:i]+(tuple(values),)+box[i+1:]


def size(box):
    return prod(map(len,box))


class Online:
    """Only a nonempty-bucket oracle and Boolean pure-box verifier.

    box is an immutable tuple of symbol lists. oracle(root,box) returns
    whether a whole box is accepted. choose(root,box,axis,blocks) must give
    the index of one failing bucket. For L=2 it is not called at all.
    """
    def __init__(self,shape,root_count,L,oracle,choose=None,plan=None):
        self.shape=tuple(shape)
        self.L=L
        self.oracle=oracle
        self.pick=choose
        self.plan=anytime(shape,L) if plan is None else tuple(plan)
        self.caps=[self.shape]
        for axis in self.plan:
            dims=list(self.caps[-1])
            check(dims[axis]>1,"invalid plan")
            dims[axis]=(dims[axis]+L-1)//L
            self.caps.append(tuple(dims))
        check(prod(self.caps[-1])==1,"incomplete plan")
        self.queue=[deque() for _ in self.caps]
        self.depth=0
        self.roots=root_count
        self.queries=0
        self.messages=0
        self.paid=0
        self.passed=0
        self.area=prod(shape)*root_count
        root=tuple(tuple(range(n)) for n in shape)
        for i in range(root_count):self.test(i,root,0)

    def test(self,r,box,step):
        self.queries+=1
        if self.oracle(r,box):
            self.passed+=size(box)
            return
        while step<len(self.plan):
            next_axis=self.plan[step]
            if len(box[next_axis])>self.caps[step+1][next_axis]:break
            step+=1
        self.queue[step].append((r,box))

    def advance(self):
        while self.depth<len(self.plan) and not self.queue[self.depth]:self.depth+=1
        if self.depth==len(self.plan):return False
        j=self.depth
        r,box=self.queue[j].popleft()
        i=self.plan[j]
        buckets=equal_groups(box[i],self.L)
        if self.L==2:
            left=0
        else:
            left=self.pick(r,box,i,buckets)
            self.messages+=1
        check(len(buckets)>1 and type(left) is int and 0<=left<len(buckets),"bad advice")
        right=tuple(t for a,group in enumerate(buckets) if a!=left for t in group)
        self.paid+=1
        self.test(r,split(box,i,buckets[left]),j+1)
        self.test(r,split(box,i,right),j)
        check(self.queries==self.roots+2*self.paid,"accounting")
        return True

    def trace(self):
        yield self.area-self.passed
        while self.advance():yield self.area-self.passed


def known(shape,r,L,s,b,oracle,choose):
    """Construct I2 without observing the number of bad points in any box."""
    programs=optimal(shape,L)
    if s==0:
        root=tuple(tuple(range(n)) for n in shape)
        check(all(oracle(i,root) for i in range(r)),"false promised bound")
        return dict(left=0,cuts=0,probes=r)
    depth=len(programs)-1
    j,bonus=divmod(b,s)
    if j>=depth:j,bonus=depth,0
    unresolved=deque()
    leftover=cuts=probes=0
    root=tuple(tuple(range(n)) for n in shape)

    def failed(a,box):
        nonlocal probes
        probes+=1
        return not oracle(a,box)

    def peel(a,box,axis):
        nonlocal cuts
        sets=equal_groups(box[axis],L)
        if len(sets)==1:return box,None
        if L==2:
            x,y=[split(box,axis,t) for t in sets]
            left,right=failed(a,x),failed(a,y)
            check(left or right,"missing obstruction")
            cuts+=1
            return (x,y if right else None) if left else (y,None)
        which=choose(a,box,axis,sets)
        check(type(which) is int and 0<=which<len(sets),"bad suggestion")
        first=split(box,axis,sets[which])
        rest=split(box,axis,[x for h,g in enumerate(sets) if h!=which for x in g])
        cuts+=1
        check(failed(a,first),"inconsistent occupied class")
        return first,rest if failed(a,rest) else None

    def execute(a,box,plan):
        nonlocal leftover
        stack=[(box,0)]
        while stack:
            item,index=stack.pop()
            if index==len(plan):
                leftover+=size(item)
                continue
            hit,other=peel(a,item,plan[index])
            stack.append((hit,index+1))
            if other is not None:stack.append((other,index))

    for a in range(r):
        if failed(a,root):unresolved.append((a,root))
    for _ in range(bonus):
        if not unresolved:break
        a,box=unresolved.popleft()
        first_word=programs[j+1][1]
        hit,other=peel(a,box,first_word[0])
        execute(a,hit,first_word[1:])
        if other is not None:unresolved.append((a,other))
    for a,box in unresolved:execute(a,box,programs[j][1])
    check(probes==r+2*cuts and cuts<=b,"fee or promised size violated")
    return dict(left=leftover,cuts=cuts,probes=probes)
