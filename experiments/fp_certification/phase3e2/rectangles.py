"""Worst-case finite confirmation capacity for m-by-n matrices with at most s holes.

Pay one unit for an arbitrary binary cut in one current row or column set.
All positive subrectangles are identifiable. Uniform weights; no wall-clock claim.
"""
from functools import lru_cache
from math import prod


def balanced(s,k):
    if k<1 or s<0:
        raise ValueError("positive number of bins required")
    a,b=divmod(s,k)
    return (k-b)*a*a+b*(a+1)**2


def sizes(s,k):
    a,b=divmod(s,k)
    return [a]*(k-b)+[a+1]*b


def plan(m,n,s,b):
    """Return loss MINIMIZED by the tree and MAXIMIZED by the placement of s holes."""
    if not all(type(x) is int for x in (m,n,s,b)) or not (1<=m and 1<=n and 0<=s<=min(m,n) and b>=0):
        raise ValueError("the minimax formula requires s<=min(m,n)")
    if not s:return 0,("clean",)
    if not b:return m*n,("none",)
    small,large=sorted((m,n))
    if b==1:
        return s*small,("peel",)
    # One clean rectangle or first remove all the inactive rows and columns.
    best=(s*s,("blocks", [s], True))
    for x in range(s+1):
        loss=m*n-(m-s+x)*(n-x)
        best=min(best,(loss,("one",x)))
    if b==2:return best
    if b>=2*s:return s,("blocks",[1]*s,True)
    if b%2==0:
        k=b//2
        return balanced(s,k),("blocks",sizes(s,k),True)
    k=(b+1)//2
    best=min(best,(balanced(s,k-1),("blocks",sizes(s,k-1),True)))
    # Smallest block carries any surplus of the shorter axis.
    for x in range(1,s//k+1):
        val=x*x+(small-s)*x+balanced(s-x,k-1)
        best=min(best,(val,("blocks",[x]+sizes(s-x,k-1),False)))
    return best


def loss(m,n,s,b):
    return plan(m,n,s,b)[0]


def _cut(axis,sub,left,right):
    return (axis,tuple(sorted(sub)),left,right)


def construct(m,n,holes,b):
    """Explicit tree for any placement. Uses supplied obstacles, never an experiment label."""
    holes=set(holes)
    if any(not 0<=i<m or not 0<=j<n for i,j in holes):
        raise ValueError("hole outside the grid")
    s=len(holes)
    _,how=plan(m,n,s,b)
    if how[0]=="clean":return 1
    if how[0]=="none":return 0

    def links(axis):
        mapping=[set() for _ in range((m,n)[axis])]
        for e in holes:mapping[e[axis]].add(e[1-axis])
        return mapping

    if how[0]=="peel":
        axis=int(m<n)
        mapping=links(axis)
        clean=[i for i,x in enumerate(mapping) if not x]
        return _cut(axis,clean,1,0) if clean else 0
    if how[0]=="one":
        # Take m-s+x rows with the fewest holes; at most x incident holes.
        mapping=links(0)
        a=sorted(range(m),key=lambda i:(len(mapping[i]),i))[:m-s+how[1]]
        columns=set(range(n)).difference(*(mapping[i] for i in a))
        if not a or not columns:return 0
        t=1 if len(columns)==n else _cut(1,columns,1,0)
        return t if len(a)==m else _cut(0,a,t,0)

    axis=int(m>n)
    mapping=links(axis)
    total=len(mapping)
    blocks,clean_extra=how[1],how[2]
    # Sorted couplings minimize total charged loss (rearrangement inequality).
    rows=sorted(range(total),key=lambda i:(-len(mapping[i]),i))
    groups=[[] for _ in blocks]
    if not clean_extra:groups[0]=rows[s:]
    weights=[count+len(g) for count,g in zip(blocks,groups,strict=True)]
    slots=sorted(k for k,r in enumerate(blocks) for _ in range(r))
    slots.sort(key=lambda k:weights[k])
    for row,group in zip(rows[:s],slots,strict=True):
        groups[group].append(row)
    if clean_extra and total>s:groups.append(rows[s:])
    tail=None
    for group in reversed(groups):
        bad=set().union(*(mapping[i] for i in group))
        branch=1 if not bad else 0 if len(bad)==(m,n)[1-axis] else _cut(1-axis,bad,0,1)
        tail=branch if tail is None else _cut(axis,group,branch,tail)
    return tail


def repair_cost(dims,unknown,bounds=None):
    """Universal sparse-perturbation certificate. bounds[p] is a sequence of axes."""
    budgets=[0]*len(dims)
    charged=0
    for x in set(unknown):
        if len(x)!=len(dims) or any(not 0<=v<n for v,n in zip(x,dims,strict=True)):
            raise ValueError("bad point")
        subset=set(range(len(dims))) if bounds is None else set(bounds[x])
        if not subset<=set(range(len(dims))):raise ValueError("unknown dimension")
        for j in subset:budgets[j]+=1
        charged+=prod(n for j,n in enumerate(dims) if j not in subset)
    return budgets,charged
