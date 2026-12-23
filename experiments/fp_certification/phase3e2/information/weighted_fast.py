"""Compute the whole weighted worst-gain curve with a sweep over tail sums."""
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from .weighted import residuals
from ..pipeline import require


class Values:
    """Two Fenwick arrays store active multiplicities and total intercepts."""
    def __init__(self,universe):
        self.coords=sorted(set(universe))
        self.n=len(self.coords)
        self.size=[0]*(self.n+1)
        self.weight=self.size.copy()
        self.total=self.raw=0

    def add(self,a,delta):
        i=bisect_left(self.coords,a)+1
        require(i<=self.n and self.coords[i-1]==a,"unknown key")
        self.total+=delta
        self.raw+=a*delta
        while i<=self.n:
            self.size[i]+=delta
            self.weight[i]+=a*delta
            i+=i&-i

    def top(self,k):
        require(0<=k<=self.total,"rank error")
        i=0
        small=self.total-k
        val=self.raw
        if not k:return 0
        for j in reversed(range(self.n.bit_length())):
            p=i+(1<<j)
            if p<=self.n and self.size[p]<=small:
                small-=self.size[p]
                val-=self.weight[p]
                i=p
        return val-small*self.coords[i]

    def at(self,j):
        """j-th largest, one-based, with multiplicity."""
        require(1<=j<=self.total,"value rank")
        small=self.total-j
        k=0
        for h in reversed(range(self.n.bit_length())):
            p=k+(1<<h)
            if p<=self.n and self.size[p]<=small:
                small-=self.size[p]
                k=p
        return self.coords[k]


def take(a,b,t,n):
    """Top n of two sorted arrays of keys x and y-t. Ignore absent zero entries."""
    n=min(n,a.total+b.total)
    lo=max(0,n-b.total)
    hi=min(n,a.total)
    while lo<hi:
        mid=(lo+hi)//2
        # Next constant can replace the smallest currently selected falling entry.
        if a.at(mid+1)>b.at(n-mid)-t:lo=mid+1
        else:hi=mid
    return a.top(lo)+b.top(n-lo)-(n-lo)*t


def profile(cells,s):
    table=residuals(cells)
    h=len(cells)
    require(type(s) is int and s>=h,"mass budget")
    roots=Counter(x[0] for x in table)
    breaks=defaultdict(Counter)
    flat=Values(a-b for row in table for a,b in zip(row,row[1:]) if a>b)
    edge=Values(a for row in table for a in row)
    for row in table:
        for a,b in zip(row,row[1:]):
            if a==b:continue
            flat.add(a-b,1)
            breaks[b][(1,a,b)]+=1
            breaks[a][(0,a,b)]+=1
    left=sum(x[0] for x in table)
    count=h
    prev=0
    ret=[]
    for t in sorted(set(breaks)|set(roots)|{0}):
        left-=(t-prev)*count
        prev=t
        count-=roots[t]
        for (begin,a,b),mult in breaks[t].items():
            if begin:
                flat.add(a-b,-mult)
                edge.add(a,mult)
            else:edge.add(a,-mult)
        z=left-take(flat,edge,t,s-h)
        require(0<=z<=left,"residual mass")
        ret.append((t,z))
    require(left==count==edge.total==flat.total==0,"incomplete sweep")
    return ret


def hull(lines,h):
    """Integer lower envelope, equal values favor the smaller threshold."""
    path=[]
    for slope,constant in reversed(lines):
        start=0
        while path:
            old,base,at=path[-1]
            den=old-slope
            start=(constant-base+den-1)//den
            if start>at:break
            path.pop()
        path.append((slope,constant,start if path else 0))
    pos=0
    values=[]
    for e in range(h+1):
        while pos+1<len(path) and path[pos+1][2]<=e:pos+=1
        slope,base,_=path[pos]
        values.append((base+slope*e,slope))
    return values


def curve(cells,s):
    return hull(profile(cells,s),len(cells))
