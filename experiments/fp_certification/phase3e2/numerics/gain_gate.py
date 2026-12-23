"""Pre-F4 decision intervals from separated extrema and runner-up distances.

No forward labels, previous ledger, model seeds, F4 minima or complete input
enumerations. Sources of evidence are fixed binary32 weights, an external
group description, and optionally the prior projected *signal only*.
"""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from ...phase3c import arithmetic as fp
from ...phase3c.checker import Kernel,require,dot

I=fp.ONE
Q=1<<44
ERROR44=2112         # Applies only under the frozen 4-64-32 projection contract.
GATE44=16


@dataclass(frozen=True)
class Summary:
    # Each of the two lexicographic extrema carries its value, the other
    # objective, and an attainable correction. dg,de are positive distances
    # to the next *distinct* primary value, None if it does not exist.
    g:int
    e:int
    eg:int
    ge:int
    zg:int
    ze:int
    zmin:int
    dg:object
    de:object
    paths:int


@dataclass(frozen=True)
class Interval:
    separate:int
    token_lo:int
    token_hi:int
    joint_lo:int
    joint_hi:int
    paths:int
    # Conditions are all exact properties of the separated extrema.
    mismatch:bool
    tied_joint:bool


def atom(g,e,z):
    return Summary(g,e,e,g,z,z,z,None,None,1)


def _least(values):
    return min((x for x in values if x is not None),default=None)


def series(rows):
    """Cartesian concatenation of blocks; no cross-block constraints here."""
    rows=tuple(rows)
    require(rows,"empty series")
    return Summary(*(sum(getattr(x,k) for x in rows) for k in
          ("g","e","eg","ge","zg","ze","zmin")),_least(x.dg for x in rows),
          _least(x.de for x in rows),prod(x.paths for x in rows))


def choice(rows):
    """Disjoint union of state paths, with additive lexicographic tie breaks."""
    rows=tuple(rows)
    require(rows,"empty choice")
    left=min(rows,key=lambda x:(x.g,-x.eg,x.zg))
    right=min(rows,key=lambda x:(-x.e,x.ge,x.ze))
    g,e=left.g,right.e
    dg=_least(x.g-g if x.g>g else x.dg for x in rows)
    de=_least(e-x.e if x.e<e else x.de for x in rows)
    return Summary(g,e,left.eg,right.ge,left.zg,right.ze,min(z.zmin for z in rows),
                   dg,de,sum(z.paths for z in rows))


def interval(s):
    """Bound a joint minimum without summing the two objectives on each path."""
    x,y=s.e-s.eg,s.ge-s.g
    under=over=min(x,y)
    if s.dg is not None and s.de is not None:
        under=min(under,s.dg+s.de)
    base=s.g-s.e
    top=min(x+s.zg,y+s.ze)
    lower=under+s.zmin
    require(0<=under<=over and lower<=top and (x==0)==(y==0),"invalid extrema")
    return Interval(base,base+under,base+over,base+lower,base+top,s.paths,
                    x>0,lower==top)


def independent(rows):
    """Sum the individually valid intervals for a Cartesian cell."""
    items=[interval(v) for v in rows]
    return Interval(*(sum(getattr(r,k) for r in items) for k in
        ("separate","token_lo","token_hi","joint_lo","joint_hi")),
        prod(v.paths for v in items),any(v.mismatch for v in items),
        all(v.tied_joint for v in items))


def decision(intervals,unit,projected=False):
    """One of both, neither, joint_only, unresolved, for the full rival set.

    When projected=True, the caller must first validate the original 3D
    table magnitude contract. The returned signs then cover the conservative
    44-bit internal projection with the final 40-bit strict-positive gate.
    """
    intervals=tuple(intervals)
    require(intervals and unit>0,"empty or invalid unit")
    g=min(z.separate for z in intervals)
    lo=min(z.joint_lo for z in intervals)
    hi=min(z.joint_hi for z in intervals)
    def passes(x):
        return x*Q>=(GATE44+ERROR44)*unit if projected else x>0
    def fails(x):
        return x*Q<GATE44*unit if projected else x<=0
    if passes(g):
        return "both"
    if fails(hi):
        return "neither"
    if fails(g) and passes(lo):
        return "joint_only"
    return "unresolved"


def coarse(signal44,loss44):
    """Sufficient exclusions for *both* real and projected decision protocols."""
    if signal44+ERROR44<=0:
        return "neither"
    if signal44>loss44+ERROR44+GATE44:
        return "both"
    return "unresolved"


class SignalGate:
    def __init__(self,w):
        self.model=k=Kernel(w)
        self.unit=1<<(k.drop+40)
        c=k.coeff
        norm=[2*max(map(abs,row)) for row in w["U"]]
        upper=max(dot(map(abs,v),norm) for v in k.r)
        C=(c[1]+c[2])*upper+c[3]+dot(c[7:7+k.d],norm)+dot(c[7+k.d:],norm)
        E=(c[5]+c[6])*max(dot(z,norm) for layer in k.z for z in layer)
        total=I*sum(C*u+(E<<k.shift) for l,u in k.ends)
        self.loss44=(total*Q+self.unit-1)//self.unit
        self.direct=lru_cache(maxsize=128)(self._direct)
        self.option=lru_cache(maxsize=4096)(self._option)
        self.edge=lru_cache(maxsize=2048)(self._edge)

    def _direct(self,q,m):
        k=self.model
        c=k.coeff
        ar=list(map(abs,k.r[q]))
        values=[]
        for delta,abs_delta,both in k.direction(m):
            a=c[0]*dot(k.r[q],delta)
            C=c[1]*dot(ar,abs_delta)+c[2]*dot(ar,both)+c[3]
            C+=dot(c[7:7+k.d],abs_delta)+dot(c[7+k.d:],both)
            values.append((a,C))
        return values

    def _option(self,i,t,m):
        k=self.model
        c=k.coeff
        return [(c[4]*dot(k.vo[i][t],delta)<<k.shift,
                (c[5]*dot(k.z[i][t],ab)+c[6]*dot(k.z[i][t],both))<<k.shift)
                for delta,ab,both in k.direction(m)]

    def _edge(self,q,m,M,i,t):
        k=self.model
        s=k.scores[q][i][t]
        require(s<=M,"score outside branch")
        h=fp.exp_neg(fp.rn(s-M))
        lo,hi=k.ends[i]
        return tuple(atom(h*(b+min(a*lo,a*hi)),h*(E+C*hi),h*(hi-lo)*min(C,max(a,0)))
               for (a,C),(b,E) in zip(self.direct(q,m),self.option(i,t,m),strict=True))

    def product(self,axes):
        """All rival directions for fixed q,m,M; no complete path is built."""
        k=self.model
        require(len(axes)==k.k and len(axes[-1])==1,"query")
        require(all(a and len(set(a))==len(a) and all(type(t) is int and 0<=t<k.v for t in a)
                    for a in axes),"axis")
        q=axes[-1][0]
        m=max(map(max,axes))
        S=[[k.scores[q][i][t] for t in row] for i,row in enumerate(axes)]
        M=max(map(max,S))
        require(m==max(map(min,axes)) and M==max(map(min,S)),"variable maximum")
        layers=[]
        for i,row in enumerate(axes):
            per_axis=[self.edge(q,m,M,i,t) for t in row]
            layers.append([choice(z) for z in zip(*per_axis,strict=True)])
        return [independent(z) for z in zip(*layers,strict=True)]

    def constrained(self,group):
        """Legacy class (q,m,n,S,mode,cut,pattern), including count constraints.

        A dynamic program over low-count, exterior, cut-hit and pivot-hit.
        Branches exclude scores above the current maximum and require a hit.
        """
        k=self.model
        q,m,n,S,mode,cut,pattern=group
        require(all(type(a) is int for a in (q,m,n,mode,cut,pattern)) and
                0<=q<=m<k.v and 0<=n<=k.k-1-(q<m) and mode in (0,1) and
                -1<=cut<m and -1<=pattern<1<<(k.k-1),"legacy group")
        require(len(set(S))==len(S) and all(type(t) is int and 0<=t<m for t in S),
                "legacy low set")
        S=set(S)
        axes=[]
        for i in range(k.k-1):
            opts=[]
            for t in range(m+1):
                if pattern>=0 and (t<m)!=bool((pattern>>i)&1):
                    continue
                if t<m and ((not mode and t not in S) or (cut>=0 and t>cut)):
                    continue
                opts.append(t)
            require(opts,"empty legacy choice")
            axes.append(opts)
        axes.append([q])
        score=k.scores[q]
        floor=max(min(score[i][t] for t in row) for i,row in enumerate(axes))
        maxima=sorted({score[i][t] for i,row in enumerate(axes) for t in row if score[i][t]>=floor})
        out={}
        for M in maxima:
            start=(0,False,cut<0,False)
            end=(n,bool(mode),True,True)
            reach={start}
            graph=[]
            for i,row in enumerate(axes):
                layer=defaultdict(list)
                for token in row:
                    if score[i][token]>M:
                        continue
                    low=i<k.k-1 and token<m
                    for state in reach:
                        count,outside,hit,peak=state
                        count+=int(low)
                        if count>n or count+max(0,k.k-i-2)<n:
                            continue
                        dest=(count,outside or (low and token not in S),
                              hit or (low and token==cut),peak or score[i][token]==M)
                        layer[dest].append((state,token))
                reach=layer.keys()
                graph.append(layer)
            if end not in reach:
                continue
            live={end}
            for i in reversed(range(k.k)):
                graph[i]={v:graph[i][v] for v in live}
                live={u for dest in graph[i].values() for u,t in dest}
            curr={start:[atom(0,0,0)]*(k.v-1)}
            size=0
            for i,row in enumerate(graph):
                nxt={}
                for v,edges in row.items():
                    size+=len(edges)
                    candidates=[[series((old,e)) for old,e in
                                zip(curr[u],self.edge(q,m,M,i,t),strict=True)] for u,t in edges]
                    nxt[v]=[choice(parts) for parts in zip(*candidates,strict=True)]
                curr=nxt
            out[M]=(size,[interval(z) for z in curr[end]])
        require(out,"no legal branches")
        return out
