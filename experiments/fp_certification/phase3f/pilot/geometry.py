"""Integer capacity formulas on a root. Omit the common low-position multiplicity."""
from itertools import accumulate
from functools import lru_cache


def profile(m,n,lengths):
    """Maximum positive mass with distinct zero slots beyond cumulative requirements."""
    seq=sorted(lengths)
    if not (m>=1 and n>=1 and all(1<=l<=n for l in seq) and sum(seq)<=m):
        raise ValueError("outside the disjoint realizability regime")
    cumulative=list(accumulate(seq))
    s=len(seq)
    states={(0,-1,0):0}
    for i in range(1,m+1):
        weight=i**n-(i-1)**n
        nexts={}
        for (t,last,b),v in states.items():
            for current in (0,1):
                u=t+int(not current and t<s and i>=cumulative[t])
                z=(u,current,b+int(last!=-1 and current!=last))
                nexts[z]=max(nexts.get(z,-1),v+weight*current)
        states=nexts
    score=[0]*m
    for (t,last,b),v in states.items():
        if t==s:score[b]=max(score[b],v)
    return list(accumulate(score,max))


def transfer(m,edges,zeros):
    """Produce an order realizing a prescribed word with at least the required zero slots."""
    if len(edges)!=len(zeros) or len(set(zeros))!=len(zeros):raise ValueError("slots")
    left=set(range(m))
    perms=[None]*m
    edges=sorted((set(e) for e in edges),key=lambda e:(len(e),sorted(e)))
    if any(not e or not e<=left for e in edges):raise ValueError("support")
    ends=list(accumulate(map(len,edges)))
    if sorted(zeros)!=list(zeros) or any(not (d<=p<=m) for p,d in zip(zeros,ends,strict=True)):
        raise ValueError("capacity")
    active=set(range(len(edges)))
    head=m
    def assign(u):
        nonlocal head
        head-=1
        perms[head]=u
        left.remove(u)
    for j in reversed(range(len(edges))):
        live=set().union(*(edges[t] for t in active))
        idle=iter(sorted(left-live))
        while head>zeros[j]:assign(next(idle))
        pivot=min(edges[j]) if j in active else min(left)
        active={k for k in active if pivot not in edges[k]}
        assign(pivot)
    if active:raise ArithmeticError("uncovered")
    for v in sorted(left):assign(v)
    return tuple(perms)


def square_sum(k,s):
    if not k:
        if s:raise ValueError("positive mass without any bins")
        return 0
    q,r=divmod(s,k)
    return k*q*q+r*(2*q+1)


def rank_two_loss(m,s,b):
    """General two-symbol run formula. Here 2*s <= m."""
    if not (s>0 and m>=2*s and b>=0):raise ValueError("outside sparse pairs")
    best=m*m
    for p in range(s+1):
        for z in range(s-p+1):
            rem=b-int(p>0)-int(z>0)
            if rem<0 or (rem<2 and s>p+z):continue
            best=min(best,2*s*s+2*p*p+z*z+2*(m-2*s)*z+square_sum(rem//2,s-p-z))
    return best


def rectangle_loss(m,s,b):
    """3E.2 scalar worst uncovered count for m by m with 2*s<=m, s>0."""
    if b==0:return m*m
    if b==1:return m*s
    if b%2==0:return square_sum(b//2,s)
    k=b//2
    return min(x*x+(m-s)*x+square_sum(k,s-x) for x in range(s//(k+1)+1))


def ordered_curve(m,n,edges):
    """Subset DP independent of the profile argument. None of the edges need be disjoint."""
    e=[sum(1<<i for i in a) for a in edges]
    @lru_cache(None)
    def search(mask,last,b):
        if not mask:return 0
        best=-1  # with an imposed neighbor bit one cannot always drop the remaining prefix
        index=mask.bit_count()
        gain=index**n-(index-1)**n
        for i in range(m):
            if not mask>>i&1:continue
            pred=mask^(1<<i)
            ok=not any(z>>i&1 and z&mask==z for z in e)
            for x in range(1+int(ok)):
                cost=int(last!=-1 and x!=last)
                if b>=cost:
                    sub=search(pred,x,b-cost)
                    if sub>=0:best=max(best,gain*x+sub)
        return best
    return [search((1<<m)-1,-1,b) for b in range(m)]


def rectangles_exact(m,s,cap):
    """Exhaust axis-subset splits. Compress equal neighborhoods into multiplicities."""
    # First s rows and columns (permuted) have a unique obstruction each.
    # In a uniform product, duplicated clean rows or columns can share the
    # trajectory of a best copy while pruning empty children, preserving budget.
    weights=[1]*s+([m-s] if s<m else [])
    whole=(1<<len(weights))-1
    bad=(1<<s)-1
    def size(mask):return sum(z for i,z in enumerate(weights) if mask>>i&1)
    @lru_cache(None)
    def solve(x,y,b):
        if not (x&y&bad):return size(x)*size(y)
        if not b:return 0
        ans=0
        for u,v in ((x,y),(y,x)):
            a=(u-1)&u
            while a:
                if a&(-u&u):
                    for t in range(b):
                        ans=max(ans,solve(a,v,t)+solve(u^a,v,b-t-1))
                a=(a-1)&u
        return ans
    return [solve(whole,whole,b) for b in range(cap+1)]

def bundle_curve(m,n,edges):
    """Alternative exact DP on ordered partitions with a common symbol in each bundle.

    For tiny tests only. Returns the maximum over the distinct union profiles.
    """
    H=tuple(sum(1<<i for i in row) for row in edges)
    univ=(1<<m)-1
    p=len(H)
    union=[0]*(1<<p)
    inter=[univ]*(1<<p)
    for mask in range(1,1<<p):
        key=mask&-mask
        word=H[key.bit_length()-1]
        union[mask]=union[mask-key]|word
        inter[mask]=inter[mask-key]&word
    # DP removes the last rank. A zero pays for one whole selected bundle
    # whose members all fit into the current prefix. Skipping a zero is allowed.
    @lru_cache(None)
    def F(left,rank,last,b):
        if union[left].bit_count()>rank:return -1
        if not rank:return 0 if not left else -1
        answer=-1
        for bit in (0,1):
            delta=int(last!=-1 and bit!=last)
            if delta>b:continue
            gain=bit*(rank**n-(rank-1)**n)
            val=F(left,rank-1,bit,b-delta)
            if val>=0:answer=max(answer,gain+val)
            if not bit:
                z=left
                while z:
                    if inter[z]:
                        val=F(left^z,rank-1,bit,b-delta)
                        if val>=0:answer=max(answer,val)
                    z=(z-1)&left
        return answer
    return [F((1<<p)-1,m,-1,b) for b in range(m)]
