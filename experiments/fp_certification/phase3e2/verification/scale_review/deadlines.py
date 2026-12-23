"""Finite C3 certificate checks with exact position envelopes and a flow lower bound."""
from collections import Counter,deque
from itertools import combinations,permutations,product
from fractions import Fraction as F
from functools import lru_cache
from math import factorial
from .schedules import require
from .rankgraphs import weight


def bits(word,m):
    return tuple(i+1 for i in range(m-1,-1,-1) if word>>i&1)


def flips(word,m):
    return sum(((word>>i)^(word>>(i+1)))&1 for i in range(m-1))


def allowed(r,p):
    return len(r)<=len(p) and all(i<=j for i,j in zip(r,p))


def deadline(p,m,n):
    """DP indexed by decreasing position deadlines. All budgets."""
    states={(0,-1,0):0}
    for r in range(m,0,-1):
        nxt={}
        for (j,z,d),v in states.items():
            for choose in (0,1):
                if choose and (j>=len(p) or p[j]<r):continue
                k=j+choose,choose,d+int(z>=0 and z!=choose)
                nxt[k]=max(nxt.get(k,0),v+choose*weight(r,n))
        states=nxt
    return [max(v for (j,z,k),v in states.items() if k<=b) for b in range(m)]


def neighbors(m,bad):
    A=tuple(i for i in range(m) if frozenset((i,)) not in bad)
    N={a:frozenset(x for x in range(m) if frozenset((a,x)) in bad) for a in A}
    return A,N


def flow_bound(m,A,N,num,den):
    """Integer-scaled source-A-raw-sink max flow and its matching cut."""
    f=2*m
    t=f+1
    adj=[{} for _ in range(t+1)]
    def add(a,b,c):
        adj[a][b]=c
        adj[b][a]=0
    for a in A:
        add(f,a,num)
        for x in N[a]:add(a,x+m,1+m*(num+den))
    for i in range(m):add(i+m,t,den)
    total=0
    while True:
        seen={f:-1}
        q=deque([f])
        while q and t not in seen:
            i=q.popleft()
            for j,k in adj[i].items():
                if k and j not in seen:
                    q.append(j)
                    seen[j]=i
        if t not in seen:break
        x=t
        links=[]
        while x!=f:
            links.append((seen[x],x))
            x=seen[x]
        step=min(adj[i][j] for i,j in links)
        for i,j in links:
            adj[i][j]-=step
            adj[j][i]+=step
        total+=step
    chosen={a for a in A if a in seen}
    paid=set().union(*(N[a] for a in chosen))
    require(total==num*(len(A)-len(chosen))+den*len(paid),"flow certificate mismatch")
    return [max(0,-((num*(len(A)-k)-total)//den)) for k in range(1,len(A)+1)]


def joint_cost(m,subset,bad):
    """Obstructions touching the reserved symbols. Subtract forced vertices first."""
    restricted=[e-subset for e in bad if not e.isdisjoint(subset)]
    if any(not e for e in restricted):return m+1
    used=set()
    for edge in sorted(restricted,key=lambda s:(len(s),tuple(sorted(s)))):
        if len(edge)==1:used.update(edge)
    total=len(used)
    for edge in sorted(restricted,key=lambda s:(len(s),tuple(sorted(s)))):
        if used.isdisjoint(edge):
            total+=1
            used.update(edge)
    return total


def lower_bounds(m,bad):
    A,N=neighbors(m,bad)
    some={a:joint_cost(m,{a},bad) for a in A}
    pairs={(a,b):joint_cost(m,{a,b},bad) for a in A for b in A if a!=b}
    degree=sorted(len(N[a]) for a in A)
    # All rational intersections of lines here have numerator <=m, denominator <=|A|.
    slopes={F(i,j) for i in range(m+1) for j in range(1,len(A)+1)}
    flow=[0]*len(A)
    for slope in slopes:
        x=flow_bound(m,A,N,slope.numerator,slope.denominator)
        flow=list(map(max,flow,x))
    cores=[]
    for k in range(1,len(A)+1):
        v=m+1
        for t in range(m+1):
            active={a for a in A if some[a]<=t}
            while active:
                survivors={a for a in active if sum(pairs[a,b]<=t for b in active if b!=a)>=k-1}
                if len(survivors)==len(active):break
                active=survivors
            if len(active)>=k:
                v=t
                break
        cores.append(v)
    cheap=[max(q,r,s) for q,r,s in zip(degree,flow,cores,strict=True)]
    return cheap,flow,cores


def exact_envelope(m,bad):
    best=[m+1]*m
    for retained in range(1<<m):
        left={i for i in range(m) if retained>>i&1}
        isolated=set(left)
        for edge in bad:
            if edge<=left:isolated-=edge
        for j in range(len(isolated)):
            best[j]=min(best[j],m-len(left))
    return tuple(m-j-k for j,k in enumerate(best) if k<=m)


def coarse(m,bad):
    A,N=neighbors(m,bad)
    k=sorted(len(N[a]-set(A)) for a in A)
    return tuple(m-j-d for j,d in enumerate(k))


def check_family(m,n,bad,check_bounds=True):
    # Binary word bit zero corresponds to earliest rank.
    computed=set()
    for order in permutations(range(m)):
        value=(1<<m)-1
        for edge in bad:value&=~(1<<max(order.index(t) for t in edge))
        computed.add(value)
    words=set()
    for z in computed:
        x=z
        while True:
            words.add(x)
            if not x:break
            x=(x-1)&z
    W={w:sum(weight(i,n) for i in bits(w,m)) for w in range(1<<m)}
    actual=[max(W[w] for w in words if flips(w,m)<=b) for b in range(m)]
    for p in computed:
        selected=bits(p,m)
        require(all(w in words for w in W if allowed(bits(w,m),selected)),"shift closure")
    e=exact_envelope(m,bad)
    observed=[bits(w,m) for w in computed]
    necessary=tuple(max(v[i] for v in observed if len(v)>i) for i in range(max(map(len,observed))))
    require(e==necessary,"isolation formula")
    c=coarse(m,bad)
    require(allowed(e,c),"coarse bound")
    if check_bounds:
        low,flow,core=lower_bounds(m,bad)
        u=tuple(m-i-v for i,v in enumerate(low) if m-i>v)
        require(allowed(e,u) and allowed(u,c),"improved deadlines")
    tight=deadline(e,m,n)
    broad=deadline(c,m,n)
    require(tight[:3]==actual[:3],"two-cut exactness")
    if actual[-1]==broad[-1]:
        require(actual==broad,"simultaneous equality")
    require(all(y<=z<=w for y,z,w in zip(actual,tight,broad,strict=True)),"envelope order")
    return dict(actual=actual,refined=tight,base=broad,rho=e,positions=sorted(words))


def run():
    out=Counter()
    for n in (2,3,4):
        for m in range(1,5):
            edges=[frozenset(t) for j in range(1,min(n,m)+1) for t in combinations(range(m),j)]
            for subset in range(1<<len(edges)):
                bad=[e for i,e in enumerate(edges) if subset>>i&1]
                joint=(m<4 or n==2 or subset%13==0)
                result=check_family(m,n,bad,joint)
                out["families"]+=1
                out["orders"]+=factorial(m)
                out["all_budgets"]+=m
                out["flow_core_tests"]+=int(joint)
                out["improved_somewhere"]+=int(result["base"]!=result["refined"])
                out["refined_gap"]+=int(result["actual"]!=result["refined"])
    example=[frozenset(x) for x in [(0,1),(0,2),(3,),(4,),(1,3),(1,4),(2,3),(2,4)]]
    gap=check_family(5,2,example)
    require(gap["actual"][3]==5 and gap["refined"][3]==6,"expected sharp gap")
    return dict(tests=out,sharp=gap)


if __name__=="__main__":
    from pathlib import Path
    import json
    data=json.dumps(run(),indent=2)+"\n"
    path=Path(__file__).with_name("deadlines.json")
    if path.exists():require(path.read_text(encoding="utf8")==data,"drift")
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(data)
    print(data)
