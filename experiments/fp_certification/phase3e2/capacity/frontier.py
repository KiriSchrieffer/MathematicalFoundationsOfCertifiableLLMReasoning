"""F4 at a fixed query, target and rounded score maximum.

No F0 labels, prior decisions or logits are used.  Costs below count positive
rectangles, not negative witnesses, binary splits, table preparation or time.
The checker must bind the supplied edge table to the intended model and graph.
"""
from math import prod
from operator import index


def _int(x):
    if type(x) is bool:
        raise TypeError("expected integer, not bool")
    return int(index(x))


def _masks(left, right, threshold):
    """Compute every F4 row neighborhood using only sorted threshold events.

    Do not form the Cartesian product. Each competitive direction adds each
    column bit once and intersects each live-row bitset once.
    """
    n,m=len(left),len(right)
    r=len(left[0])
    allcols=(1<<m)-1
    rows=[allcols]*n
    active=[]
    for j in range(r):
        a=[x[j] for x in left]
        b=[y[j] for y in right]
        if min(a)+min(b) >= threshold:
            continue
        if max(a)+max(b) < threshold:
            return [0]*n,None
        active.append(j)
        order=sorted(range(m),key=b.__getitem__,reverse=True)
        cols=p=0
        for u in sorted(range(n),key=a.__getitem__):
            target=threshold-a[u]
            while p<m and b[order[p]]>=target:
                cols |= 1<<order[p]
                p+=1
            rows[u] &= cols
    return rows,active


def _chains(rows):
    """Minimum chain partition of the distinct nonempty row masks (Dilworth)."""
    owners={}
    for u,mask in enumerate(rows):
        if mask:
            owners.setdefault(mask,[]).append(u)
    labels=sorted(owners,key=lambda x:(x.bit_count(),x))
    size=len(labels)
    if not labels:
        return []
    if all(x & ~y == 0 for x,y in zip(labels,labels[1:])):
        return [[(m,owners[m]) for m in labels]]
    arrows=[[v for v in range(i+1,size) if m & ~labels[v] == 0]
            for i,m in enumerate(labels)]
    pred=[-1]*size

    def augment(i,seen):
        for v in arrows[i]:
            if v in seen:
                continue
            seen.add(v)
            if pred[v]<0 or augment(pred[v],seen):
                pred[v]=i
                return True
        return False

    for i in range(size):
        augment(i,set())
    nxt={u:v for v,u in enumerate(pred) if u>=0}
    chains=[]
    for i in range(size):
        if pred[i]<0:
            chain=[]
            while True:
                x=labels[i]
                chain.append((x,owners[x]))
                if i not in nxt:
                    break
                i=nxt[i]
            chains.append(chain)
    return chains


def _curve(chain, budget):
    """Nested rows, increasing support. One rectangle per positive strip."""
    n=len(chain)
    cost=min(n,budget)
    sizes=[0]
    for _,owners in chain:
        sizes.append(sizes[-1]+len(owners))
    opt=[[0]*(n+1)]
    first=[[-1]*(n+1)]
    for _ in range(cost):
        prev=opt[-1]
        values=prev.copy()
        starts=[-1]*(n+1)
        for i in range(1,n+1):
            for h in range(i):
                v=prev[h]+(sizes[i]-sizes[h])*chain[h][0].bit_count()
                if v>values[i]:
                    starts[i],values[i]=h,v
        opt.append(values)
        first.append(starts)
    return [a[-1] for a in opt],first


def _positive(rows, budget):
    """Exact maximum within chain-confined certificates; upper bound on arbitrary boxes."""
    chains=_chains(rows)
    unique=sum(map(len,chains))
    k=min(unique,budget) if budget is not None else unique
    by=[_curve(chain,k) for chain in chains]
    values=[0]*(k+1)
    bounds=values.copy()
    allocations=[]
    for curve,_ in by:
        combined=values.copy()
        take=[0]*(k+1)
        for limit in range(k+1):
            bounds[limit]+=curve[min(limit,len(curve)-1)]
            for count in range(1,min(limit+1,len(curve))):
                candidate=values[limit-count]+curve[count]
                if candidate>combined[limit]:
                    combined[limit],take[limit]=candidate,count
        values=combined
        allocations.append(take)
    plan=[]
    limit=k
    for chain,(_,first),take in zip(reversed(chains),reversed(by),reversed(allocations),strict=True):
        left=take[limit]
        limit-=left
        i=len(chain)
        while left and i:
            j=first[left][i]
            left-=1
            if j>=0:
                plan.append((sorted(t for _,group in chain[j:i] for t in group),chain[j][0]))
                i=j
    plan.reverse()
    return plan,values,bounds,chains


def _bits(mask):
    out=[]
    while mask:
        bit=mask & -mask
        out.append(bit.bit_length()-1)
        mask-=bit
    return out


def solve(A,B,threshold=16,budget=None):
    """For two free axes return a rectangular lower plan and upper curve.

    A[u], B[v] are integer local scores across competing classes only.
    All fixed terms have been absorbed once. threshold is the least valid
    integer. A positive atom has A[u][j]+B[v][j]>=threshold for all j.
    Result indices are zero-based offsets, not token IDs. Curves saturate
    after len(lower)-1. Both curves are exact if the row masks are nested.
    """
    left=[tuple(map(_int,row)) for row in A]
    right=[tuple(map(_int,row)) for row in B]
    threshold=_int(threshold)
    if (not left or not right or not left[0] or
            any(len(x)!=len(left[0]) for x in (*left,*right))):
        raise ValueError("expected nonempty integer score tables of equal width")
    if budget is not None:
        budget=_int(budget)
        if budget<0:
            raise ValueError("negative positive-rectangle budget")
    rows,active=_masks(left,right,threshold)
    plan,lower,upper,chains=_positive(rows,budget)
    allcols=(1<<len(right))-1
    occupied=[0]*len(left)
    positive=[]
    for indices,mask in plan:
        for u in indices:
            if mask & ~rows[u] or mask & occupied[u]:
                raise ArithmeticError("invalid rectangle reconstruction")
            occupied[u]|=mask
        positive.append([indices,_bits(mask)])
    remaining={}
    for u,mask in enumerate(occupied):
        if mask!=allcols:
            remaining.setdefault(allcols ^ mask,[]).append(u)
    unproved=[[indices,_bits(mask)] for mask,indices in remaining.items()]
    size=sum(x.bit_count() for x in rows)
    if sum(x.bit_count() for x in occupied)!=lower[-1]:
        raise ArithmeticError("coverage disagreement")
    return dict(active=active,rows=rows,positive=positive,unproved=unproved,
                lower=lower,upper=upper,width=len(chains),support=size,
                chain_lengths=list(map(len,chains)),
                all_cost=sum(map(len,chains)),covered=lower[-1])


def classify(cell,edge,threshold=16,budget=None):
    """Adapt a validated 3D.2 cell to solve(); no model or archive lookup.

    Returned positive and unproved entries are lists of four token axes.
    At saturation unproved means F4-unproved, never F0-wrong. For a
    restricted budget it also includes valid cells omitted by the plan.
    """
    root,axes,identifiers,m=cell
    if len(axes)!=4 or len(identifiers)!=4 or len(axes[-1])!=1:
        raise ValueError("expected a four-slot cell with a fixed query")
    m=_int(m)
    free=[]
    rivals=[j for j in range(len(edge[0])) if j!=m]
    if not 0<=m<=len(rivals):
        raise ValueError("target outside vocabulary")
    for i,(axis,idx) in enumerate(zip(axes,identifiers,strict=True)):
        if not axis or len(axis)!=len(idx) or len(set(axis))!=len(axis):
            raise ValueError("bad axis or mismatched edge indices")
        if any(not 0<=_int(pos)<len(edge) for pos in idx):
            raise ValueError("invalid edge index")
        if any(not 0<=_int(t)<=m for t in axis):
            raise ValueError("token outside target")
        if len(axis)>1:
            free.append(i)
    if len(free)>2:
        raise ValueError("slice to at most two variable axes before calling")
    if max(map(min,axes))!=m:
        raise ValueError("no fixed target occurrence")
    i,j=(free+[p for p in range(4) if p not in free])[:2]
    fixed=[p for p in range(4) if p not in (i,j)]
    offset=[sum(_int(edge[identifiers[p][0]][r]) for p in fixed) for r in rivals]
    left=[[_int(edge[key][r])+offset[k] for k,r in enumerate(rivals)]
          for key in identifiers[i]]
    right=[[_int(edge[key][r]) for r in rivals] for key in identifiers[j]]
    result=solve(left,right,threshold,budget)
    for field in ("positive","unproved"):
        mapped=[]
        for us,vs in result[field]:
            item=[list(a) for a in axes]
            item[i]=[axes[i][u] for u in us]
            item[j]=[axes[j][v] for v in vs]
            mapped.append(item)
        result[field]=mapped
    result.update(root=_int(root),free=len(free),row_axis=i,col_axis=j,
                  size=prod(map(len,axes)))
    return result


def summarize_cells(cells,edge,threshold=16):
    """Unweighted input counts for disjoint cells, also counts unsupported cells."""
    from collections import Counter
    counts=Counter()
    tables=[]
    for cell in cells:
        nfree=sum(len(a)>1 for a in cell[1])
        counts["inputs"]+=prod(map(len,cell[1]))
        counts["cells"]+=1
        if nfree>2:
            counts["unsupported"]+=1
            counts["unsupported_inputs"]+=prod(map(len,cell[1]))
            continue
        result=classify(cell,edge,threshold)
        counts[f"free_{nfree}"]+=1
        counts[f"support_{nfree}"]+=result["support"]
        counts["F4_support"]+=result["support"]
        counts["F4_boxes"]+=len(result["positive"])
        counts["residual_boxes"]+=len(result["unproved"])
        if nfree==2:
            tables.append(result)
            counts["two_axis_inputs"]+=result["size"]
            counts["two_axis_non_nested"]+=result["width"]>1
            counts["two_axis_mixed"]+=0<result["support"]<result["size"]
            counts["two_axis_boxes"]+=len(result["positive"])
    counts["two_axis_largest_cover"]=max((item["all_cost"] for item in tables),default=0)
    return dict(counts)
