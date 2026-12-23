"""Exact instance-specific unknown-budget scheduling on S3 positive runs.

All statistics for a run are already known. A size-two run pays zero at its first
cut. This module does not run ranking, certify model outputs or time proof work.
"""
from fractions import Fraction as F
from itertools import accumulate

ONE=F(1)
ZERO=F(0)


def require(condition,reason):
    if not condition:raise ValueError(reason)


def canonical(single,double,free=0):
    def group(seq):
        nums=tuple(map(F,seq))
        require(all(n>=0 for n in nums),"negative run reward")
        return tuple(sorted((n for n in nums if n>0),reverse=True))
    free=F(free)
    require(free>=0,"negative free mass")
    return group(single),group(double),free


def gains(a,b,free,path):
    out=[free]
    i=j=0
    for p in path:
        if p=="1" and i<len(a):
            out.append(out[-1]+a[i])
            i+=1
        elif p=="2" and j<len(b):
            out.extend((out[-1],out[-1]+b[j]))
            j+=1
        else: raise ValueError("invalid schedule")
    require((i,j)==(len(a),len(b)),"incomplete schedule")
    return out


def pair_path(a,b,odd):
    take=int(odd and bool(a))
    # No dummy cut is actually paid. A last unmatched single is processed alone.
    pieces=[(sum(a[i:i+2]),"1"*len(a[i:i+2])) for i in range(take,len(a),2)]
    pieces.extend((t,"2") for t in b)
    pieces.sort(key=lambda e:-e[0])
    return "1"*take+"".join(v for _,v in pieces)


def offline(a,b,free):
    g0=gains(a,b,free,pair_path(a,b,False))
    g1=gains(a,b,free,pair_path(a,b,True))
    return [y if t%2 else x for t,(x,y) in enumerate(zip(g0,g1,strict=True))]


def optimize_path(a,b,free,prices,mode):
    """Maximize either the minimum prefix ratio or the sum at given nonnegative prices."""
    require(mode in ("bottleneck","sum"),"unknown mode")
    def arc(t,v):
        if mode=="sum":return v*prices[t]
        return v/prices[t] if prices[t] else ONE
    merge=min if mode=="bottleneck" else sum
    P=list(accumulate(a,initial=free))
    Q=list(accumulate(b,initial=ZERO))
    dp={}
    previous={}
    for i,x in enumerate(P):
        for j,y in enumerate(Q):
            t=i+2*j
            if not t:
                dp[0,0]=arc(t,free)
                continue
            choices=[]
            if i:
                choices.append((merge([dp[i-1,j],arc(t,x+y)]),"1"))
            if j:
                choices.append((merge([dp[i,j-1],arc(t-1,x+Q[j-1]),arc(t,x+y)]),"2"))
            dp[i,j],previous[i,j]=max(choices)
    i,j=len(a),len(b)
    back=[]
    while i or j:
        k=previous[i,j]
        back.append(k)
        if k=="1":i-=1
        else:j-=1
    return dp[len(a),len(b)],"".join(reversed(back))


def packing_dual(rows,objective):
    """Exact simplex for max c.u s.t. G u <= 1, u>=0. Also return its dual."""
    m,n=len(rows),len(objective)
    tableau=[list(v)+[F(i==k) for k in range(m)]+[ONE] for i,v in enumerate(rows)]
    tableau.append([-v for v in objective]+[ZERO]*(m+1))
    basis=list(range(n,n+m))
    while True:
        col=next((i for i,v in enumerate(tableau[-1][:-1]) if v<0),None)
        if col is None:break
        candidates=[(r[-1]/r[col],basis[k],k) for k,r in enumerate(tableau[:-1]) if r[col]>0]
        require(bool(candidates),"unbounded restricted dual")
        _,_,k=min(candidates)
        pivot=tableau[k][col]
        basis[k]=col
        tableau[k]=[v/pivot for v in tableau[k]]
        row=tableau[k]
        for h,r in enumerate(tableau):
            if h==k or not r[col]:continue
            m0=r[col]
            tableau[h]=[u-m0*v for u,v in zip(r,row,strict=True)]
    primal=[ZERO]*n
    for i,col in enumerate(basis):
        if col<n:primal[col]=tableau[i][-1]
    dual=tableau[-1][n:n+m]
    value=tableau[-1][-1]
    require(sum(dual)==value==sum(x*y for x,y in zip(primal,objective,strict=True)),
            "LP consistency")
    require(min([*primal,*dual],default=0)>=0,"negative LP variable")
    return value,primal,dual


def solve(single,double,free=0):
    a,b,free=canonical(single,double,free)
    opt=offline(a,b,free)
    det,path=optimize_path(a,b,free,opt,"bottleneck")
    if not opt[-1]:
        return dict(randomized=ONE,deterministic=ONE,path=path,policy={path:ONE},
                    budget={},opt=opt,priced=0)
    schedules=list(dict.fromkeys([pair_path(a,b,False),pair_path(a,b,True)]))
    while True:
        table=[gains(a,b,free,p) for p in schedules]
        value,prices,coeff=packing_dual(table,opt)
        max_price,p=optimize_path(a,b,free,prices,"sum")
        if max_price<=1:break
        require(p not in schedules,"nonseparating oracle")
        schedules.append(p)
    policy={s:z/value for s,z in zip(schedules,coeff,strict=True) if z}
    budget={t:v*opt[t]/value for t,v in enumerate(prices) if v and opt[t]}
    return dict(randomized=1/value,deterministic=det,path=path,policy=policy,
                budget=budget,opt=opt,priced=len(schedules))


def check(single,double,free,solution):
    """Verify primal and dual witnesses by the prefix inequalities and a max-weight path."""
    a,b,f=canonical(single,double,free)
    opt=solution["opt"]
    n=len(a)+2*len(b)
    prefix_a=list(accumulate(a,initial=f))
    prefix_b=list(accumulate(b,initial=ZERO))
    direct=[ZERO]*(n+1)
    for i,x in enumerate(prefix_a):
        for j,y in enumerate(prefix_b):
            direct[i+2*j]=max(direct[i+2*j],x+y)
    require(list(accumulate(direct,max))==opt,"offline mismatch")
    v=solution["randomized"]
    p=solution["policy"]
    q=solution["budget"]
    require(all(t in range(n+1) and opt[t]>0 for t in q),"bad budget")
    require(all(z>=0 for z in (*p.values(),*q.values())) and sum(p.values())==1 and
            sum(q.values())==int(bool(opt[-1])),"bad weights")
    expected=[ZERO]*(n+1)
    for path,w in p.items():
        for t,g in enumerate(gains(a,b,f,path)):
            expected[t]+=w*g
    require(all(x>=v*y for x,y in zip(expected,opt,strict=True)),"primal violated")
    score=[q.get(t,ZERO)/z if z else ZERO for t,z in enumerate(opt)]
    best,_=optimize_path(a,b,f,score,"sum")
    require(best<=v,"dual violated")
    g=gains(a,b,f,solution["path"])
    det=min((x/y for x,y in zip(g,opt,strict=True) if y),default=ONE)
    require(det==solution["deterministic"]<=v and F(1,2)<=v<=1,"invalid ratio")
    return True
