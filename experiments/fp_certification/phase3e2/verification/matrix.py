"""Independent checkers for finite-set proofs. No calls to capacity formulas."""
from functools import lru_cache


def check(m,n,holes,tree):
    """Resolve every subset cut, not just a proposed scalar value."""
    if type(m) is not int or type(n) is not int or m<1 or n<1:
        raise ValueError("bad shape")
    # This input is consulted at every accepting leaf, including when the
    # caller supplied a one-shot generator. Validate before deduplication.
    points=set()
    for i,j in holes:
        if type(i) is not int or type(j) is not int or not (0<=i<m and 0<=j<n):
            raise ValueError("obstacle not in grid")
        points.add((i,j))
    holes=frozenset(points)
    def visit(rows,cols,node):
        if type(node) is int and node in (0,1):
            if node and any(i in rows and j in cols for i,j in holes):
                raise ValueError("unsound positive rectangle")
            return 0, (0 if node else len(rows)*len(cols))
        if not isinstance(node,tuple) or len(node)!=4:raise ValueError("not a node")
        axis,S,l,r=node
        if type(axis) is not int or axis not in (0,1):raise ValueError("invalid coordinate")
        if type(S) not in (tuple,list,set,frozenset) or any(type(x) is not int for x in S):
            raise ValueError("invalid subset")
        full=cols if axis else rows
        small=set(S)
        if not small or not small<full or len(small)!=len(S):raise ValueError("bad split")
        rest=full-small
        a,x=visit(rows,small,l) if axis else visit(small,cols,l)
        b,y=visit(rows,rest,r) if axis else visit(rest,cols,r)
        return a+b+1,x+y
    return visit(set(range(m)),set(range(n)),tree)


@lru_cache(None)
def matching_loss(m,n,s,budget):
    """Exact optimal value via the symmetries of a partial matching."""
    if s==0:return 0
    if budget==0:return m*n
    if m>n:return matching_loss(n,m,s,budget)
    best=m*n
    for a,c in ((m,n),(n,m)):
        for size in range(1,a//2+1):
            for h in range(max(0,s+size-a),min(s,size)+1):
                for k in range(budget):
                    L=matching_loss(size,c,h,k)
                    if L>=best:continue
                    R=matching_loss(a-size,c,s-h,budget-1-k)
                    best=min(best,L+R)
    return best


def exact(m,n,holes,budget):
    """All row and column bipartitions on a tiny arbitrary obstacle matrix."""
    bad=[0]*m
    for i,j in holes:bad[i]|=1<<j

    @lru_cache(None)
    def f(x,y,b):
        if not any((x>>i)&1 and (mask&y) for i,mask in enumerate(bad)):return 0
        area=x.bit_count()*y.bit_count()
        if b==0:return area
        best=area
        for axis,total in enumerate((x,y)):
            s=(total-1)&total
            while s:
                if s < (total^s):
                    for k in range(b):
                        if axis:
                            z=f(x,s,k)+f(x,total^s,b-k-1)
                        else:
                            z=f(s,y,k)+f(total^s,y,b-k-1)
                        best=min(best,z)
                s=(s-1)&total
        return best
    return [f((1<<m)-1,(1<<n)-1,k) for k in range(budget+1)]
