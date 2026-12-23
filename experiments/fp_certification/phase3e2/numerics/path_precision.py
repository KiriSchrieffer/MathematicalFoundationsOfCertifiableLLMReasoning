"""Path representability by extremal edge-containing paths.

Inputs are binary32 integers in units of 2^-149; real path sums stay
integers. The solver is independent of all floating-point simulators.
Every edge (u,v,w) must satisfy 0 <= u < v < n. Source is 0, sink is n-1.
Parallel edges and unreachable vertices are allowed.
"""
MAX=((1<<24)-1)<<253
MODES=("final","prefix","ordered","any")


def width(value):
    """Minimum significant-bit count with unrestricted exponents."""
    x=abs(value)
    return x.bit_length()-(x & -x).bit_length()+1 if x else 0


def _trim(n,edges):
    if type(n) is not int or n<2:
        raise ValueError("invalid vertex count")
    forward=[False]*n
    backward=[False]*n
    forward[0]=backward[-1]=True
    adj=[[] for _ in range(n)]
    for e,(u,v,w) in enumerate(edges):
        if (any(type(z) is not int for z in (u,v,w)) or not 0<=u<v<n
                or abs(w)>MAX or width(w)>24):
            raise ValueError("invalid weighted edge")
        adj[u].append(e)
    for u in range(n):
        if forward[u]:
            for e in adj[u]:
                forward[edges[e][1]]=True
    if not forward[-1]:
        raise ValueError("no legal path")
    for u in range(n-2,-1,-1):
        backward[u]=any(backward[edges[e][1]] for e in adj[u])
    return [i for i in range(n) if forward[i] and backward[i]]


def _graph(n,edges,mode):
    live=_trim(n,edges)
    used=set(live)
    shift=int(mode=="ordered")
    extra=int(mode in ("prefix","ordered"))
    size=n+shift+extra
    arcs=[]
    for u,v,w in edges:
        if u in used and v in used:
            arcs.append((u+shift,v+shift,w))
            if mode=="any":
                arcs.append((u,v,0))
    for u in live:
        if shift:
            arcs.append((0,u+1,0))
        if extra:
            arcs.append((u+shift,size-1,0))
    return size,arcs


def _pass(n,arcs,maximize):
    start=[None]*n
    stop=[None]*n
    left=[None]*n
    right=[None]*n
    outgoing=[[] for _ in range(n)]
    for e,(u,v,_) in enumerate(arcs):
        outgoing[u].append(e)
    start[0]=stop[-1]=0
    for u in range(n):
        for e in outgoing[u]:
            _,v,w=arcs[e]
            value=start[u]+w
            if start[v] is None or (value>start[v] if maximize else value<start[v]):
                start[v],left[v]=value,e
    for u in range(n-2,-1,-1):
        for e in outgoing[u]:
            _,v,w=arcs[e]
            value=w+stop[v]
            if stop[u] is None or (value>stop[u] if maximize else value<stop[u]):
                stop[u],right[u]=value,e
    return start,stop,left,right


def _path(arcs,left,right,k):
    u,v,_=arcs[k]
    path=[]
    while left[u] is not None:
        path.append(left[u])
        u=arcs[left[u]][0]
    path.reverse()
    path.append(k)
    while right[v] is not None:
        path.append(right[v])
        v=arcs[right[v]][1]
    return path


def certify(n,edges,mode="prefix"):
    """Return rational potentials, an attained maximum width and a range witness."""
    if mode not in MODES:
        raise ValueError("unsupported mode")
    edges=list(edges)
    size,arcs=_graph(n,edges,mode)
    proof=dict(mode=mode)
    best_p=extreme=-1
    for flag,tag in ((True,"max"),(False,"min")):
        start,stop,left,right=_pass(size,arcs,flag)
        proof[tag]=dict(start=start,stop=stop)
        for index,(u,v,x) in enumerate(arcs):
            amount=start[u]+x+stop[v]
            p=width(amount)
            if p>best_p:
                best_p=p
                pp=(left,right,index)
            if abs(amount)>extreme:
                extreme=abs(amount)
                pe=(left,right,index)
    proof.update(max_bits=best_p,max_abs=extreme,exact=(best_p<=24 and extreme<=MAX),
                 bit_witness=_path(arcs,*pp),range_witness=_path(arcs,*pe))
    return proof


def cartesian(rows,mode="prefix"):
    """Linear-time count of required bits, independently of the DAG solver.

    Rows are independent *nonnegative* binary32 terms. For 'any' a skipped
    position is a zero option. An ordered bracketing admits every segment.
    """
    rows=[tuple(row) for row in rows]
    if not rows or not all(rows) or mode not in MODES:
        raise ValueError("empty cell or mode")
    if any(type(x) is not int or x<0 or x>MAX or width(x)>24 for row in rows for x in row):
        raise ValueError("expected nonnegative finite binary32 values")
    maxima=list(map(max,rows))
    total=sum(maxima)
    p=width(total)
    prefix=0
    for a,row in zip(maxima,rows,strict=True):
        prefix+=a
        if mode in ("prefix","ordered"):
            p=max(p,width(prefix))
        if mode=="ordered":
            p=max(p,width(total-prefix))
        if mode=="any":
            p=max(p,width(total-a))
        for b in row:
            p=max(p,width(total-a+b))
    return dict(max_bits=p,max_abs=total,exact=p<=24 and total<=MAX)


def all_widths(rows):
    """All four widths in one pass, validating the nonnegative grid once."""
    rows=[tuple(row) for row in rows]
    if not rows or not all(rows):
        raise ValueError("empty cell")
    maxima=list(map(max,rows))
    total=sum(maxima)
    prefix=0
    final=other=segments=skips=0
    for a,row in zip(maxima,rows,strict=True):
        prefix+=a
        other=max(other,width(prefix))
        segments=max(segments,width(total-prefix))
        skips=max(skips,width(total-a))
        for x in row:
            if type(x) is not int or x<0 or x>MAX or width(x)>24:
                raise ValueError("non-grid operand")
            final=max(final,width(total-a+x))
    return (final,max(final,other),max(final,other,segments),max(final,skips))
