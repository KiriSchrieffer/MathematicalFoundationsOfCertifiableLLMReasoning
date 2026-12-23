"""Independent exact rank optimizer. No class profiles, quotient counts, or legacy recurrences.

Discarding a possible last label is justified by an explicit map into a
different residual language. Combine resulting full words by tail dominance,
then compute all cut prices by charging entire rejection intervals.
"""
from .io import need,require
from .rules import MAX_NODES,MAX_FRONTIER,MAX_WORK
from collections import Counter
from functools import lru_cache


def atoms(mask):
    while mask:
        x=mask&-mask
        yield x
        mask-=x


def deadlines(m,word):
    return tuple(i+1 for i in range(m) if not word>>i&1)


@lru_cache(24000)
def losses(m,n,d):
    """Minimal lost counts for b=0,...,m-1; values are integers before D."""
    if not d:return (0,)*m
    need(1<=d[0]<=d[-1]<=m and all(x<y for x,y in zip(d,d[1:])),"deadlines")
    W=[x**n for x in range(m+1)]
    L=len(d)
    # A boundary strictly inside a consecutive string of deadlines can be
    # pushed to its end without increasing cost (move the next zero earlier).
    stops=[0]+[i for i in range(1,L) if d[i]>d[i-1]+1]+[L]
    bmax=min(m-1,2*(len(stops)-1))
    table={0:{0:0}}
    for i in stops[1:]:
        scores={1:W[d[i-1]]} if bmax else {}
        for j,prior in table.items():
            w=W[d[i-1]]-W[d[i-1]-(i-j)]
            for k,p in prior.items():
                if k+2<=bmax:
                    scores[k+2]=min(scores.get(k+2,W[m]),p+w)
        table[i]=scores
    best=[W[m]]*m
    for j,prior in table.items():
        tail=W[m]-W[m-L+j]
        for k,p in prior.items():
            used=k+(j<L)
            if used<=bmax:best[used]=min(best[used],p+tail)
    for i in range(1,m):best[i]=min(best[i],best[i-1])
    need(best[-1]==sum(W[r]-W[r-1] for r in d),"saturation")
    return tuple(best)


def curve(m,n,allowed):
    # allowed are 1-based rank indices. 'Empty' has no positive ranks.
    allowed=tuple(allowed)
    need(all(1<=j<=m for j in allowed) and len(set(allowed))==len(allowed),"rank indices")
    d=deadlines(m,sum(1<<(j-1) for j in allowed))
    return tuple(m**n-w for w in losses(m,n,d))


def dominates(a,b):
    """Each bit of b can be matched to a distinct bit in a at least as far right."""
    while b:
        if a.bit_length()<b.bit_length():return False
        a^=1<<(a.bit_length()-1)
        b^=1<<(b.bit_length()-1)
    return True


def pareto(words,meter):
    c=[]
    for x in sorted(set(words),reverse=True):
        meter.spend(1+len(c)*max(1,x.bit_count()))
        if not any(dominates(y,x) for y in c):c.append(x)
        require(len(c)<=MAX_FRONTIER,"frontier too large")
    return tuple(c)


class Meter:
    def __init__(self):
        self.work=0
        self.nodes=0
    def spend(self,n):
        self.work+=n
        require(self.work<=MAX_WORK,"verification work limit")

class Language:
    def __init__(self,m,edges,meter=None):
        self.meter=meter or Meter()
        self.m=m
        self.full=(1<<m)-1
        self.edges=frozenset(edges)
        need(all(0<t<=self.full for t in self.edges),"low alphabet")
        self.stats=Counter()
        self.cache={}

    def solve(self,mask,edges):
        # In every call edges is the family induced on mask. Cache by the
        # labelled subset, with no identification of anonymous vertices.
        if mask in self.cache:return self.cache[mask]
        self.stats["subsets"]+=1
        self.meter.nodes+=1
        require(self.meter.nodes<=MAX_NODES,"verification state limit")
        self.meter.spend(1+len(edges)*(6+6*mask.bit_count()))
        if not edges:
            self.cache[mask]=((1<<mask.bit_count())-1,)
            return self.cache[mask]
        active=0
        for e in edges:active|=e
        if mask!=active:
            self.stats["free_vertices_shifted"]+=(mask^active).bit_count()
            high=(1<<mask.bit_count())-(1<<active.bit_count())
            ans=tuple(v|high for v in self.solve(active,edges))
        else:
            # All possible final ranks are refused. Deleting b is at least
            # as good as deleting a if every edge introduced by retaining a
            # instead of b already has its exchanged image in the old graph.
            links={v:[] for v in atoms(mask)}
            for e in edges:
                for v in atoms(e):links[v].append(e-v)
            keep=[]
            for a in sorted(links,key=lambda v:(-len(links[v]),v)):
                # H[without b], transported to H[without a] by a->b, is
                # contained in H[without a]. No assumption of equality.
                for b in keep:
                    if all((z&b) or (z|b) in edges for z in links[a]):
                        self.stats["replaced_choices"]+=1
                        self.stats["strict_replacements"]+=int(len(links[b])>len(links[a]))
                        break
                else:keep.append(a)
            options=[]
            for a in keep:
                self.stats["last_choices"]+=1
                rest=frozenset(e for e in edges if not e&a)
                options.extend(self.solve(mask^a,rest))
            ans=pareto(options,self.meter)
            self.stats["tail_removals"]+=len(options)-len(ans)
        self.cache[mask]=ans
        return ans

    def frontier(self):return self.solve(self.full,self.edges)

    def values(self,n):
        m=self.m
        zones=[losses(m,n,deadlines(m,f)) for f in self.frontier()]
        return tuple(m**n-min(t) for t in zip(*zones,strict=True))
