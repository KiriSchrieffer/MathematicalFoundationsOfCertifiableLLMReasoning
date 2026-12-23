"""Directed prefix ranges, analytical suffix. No labels, examples, or file access.

The routine takes a previously certified enclosure for actual hidden outputs y.
All endpoints and readout weights are binary32 integers in units I^-1.
Only the first p<d rounded outputs of the scalar prefix sums are evaluated.
The lower bound is unweighted, in units I^-2, on the target-minus-rival logit.
"""
from ...phase3c.arithmetic import ONE as I, MAX, rn
from ...phase3c.checker import require


def radius(x):
    """Absolute binary32 RN error at magnitude x/I^2, in units I^-2."""
    require(0 <= x <= MAX * I, "readout enclosure not proved finite")
    return 0 if not x else 1 << max(148, x.bit_length()-25)


def readout(Y, u, v, prefix=0):
    """Bound a pair by cutting both ordered sums after prefix operations.

    value[0] is the bound in I^-2. The remaining fields audit the prefix
    and suffix terms. Valid provided Y encloses all actual y. Reject on range
    uncertainty rather than taking bounds across a possibly infinite node.
    """
    d=len(Y)
    require(type(prefix) is int and 0<=prefix<d and len(u)==len(v)==d,"invalid split")
    # Prefix cumulative endpoints in I^-1.
    low=[0,0]
    high=[0,0]
    for (a,b),wm,wj in zip(Y[:prefix],u[:prefix],v[:prefix],strict=True):
        require(a<=b,"interval")
        for j,w in enumerate((wm,wj)):
            pa,pb=rn(a*w,I),rn(b*w,I)
            low[j]=rn(low[j]+min(pa,pb))
            high[j]=rn(high[j]+max(pa,pb))
    prefix_gap=(low[0]-high[1])*I
    L=[s*I for s in low]
    R=[s*I for s in high]
    losses=[0,0]
    suffix_gap=0
    for i in range(prefix,d):
        a,b=Y[i]
        require(a<=b,"interval")
        delta=u[i]-v[i]
        suffix_gap+=min(a*delta,b*delta)
        for j,w in enumerate((u[i],v[i])):
            left,right=sorted((a*w,b*w))
            L[j]+=left
            R[j]+=right
            losses[j]+=radius(max(abs(left),abs(right)))
            if i>0:
                losses[j]+=radius(max(-L[j],R[j])+losses[j])
    return prefix_gap+suffix_gap-sum(losses),prefix_gap,suffix_gap,*losses


def pair_bound(Y, u, v, p):
    """Convenience wrapper returning a signed *directed* integer lower endpoint."""
    return readout(Y,u,v,p)[0]
