"""A small, independently testable Pareto DP for ordered readout changes."""
from dataclasses import dataclass
from collections import Counter
from ..pipeline import require
from ...phase3c.checker import decode
from ...phase3c import arithmetic as fp
I=fp.ONE


def neighbors(x,h):
    require(type(x) is int and type(h) is int and 0<=h and fp.rn(x)==x,"ordered binary32")
    n=abs(x)
    shift=max(0,n.bit_length()-24)
    rank=((n>>shift)+(shift<<23))*(-1 if x<0 else 1)
    require(abs(rank)+h<=0x7f7fffff,"perturbation could be nonfinite")
    def value(a):return decode(abs(a))*(-1 if a<0 else 1)
    require(value(rank)==x,"encoded value")
    return value(rank-h),value(rank+h)


def envelope(U,h):
    W=[]
    for row in U:
        opts=[]
        for w in row:
            a,b=neighbors(w,h)
            require(-4096*I<=a<=w<=b<=4096*I,"uniform range")
            opts.append(tuple(sorted({a,w,b}|({0} if a<=0<=b else set()))))
        W.append(opts)
    return W


def prices(Y,U,box,m,j,strong):
    """Return per-row (target, rival, u_m, u_j) for immutable and paid rows."""
    require(m!=j and len(Y)==len(U)==len(box),"labels and size")
    records=[]
    for (l,h),w,v in zip(Y,U,box,strict=True):
        options=[]
        for paid in (False,True):
            a=v[m] if paid else (w[m],)
            b=v[j] if paid else (w[j],)
            if strong:
                p,x=min((max(l*z,h*z),z) for z in a)
                q,y=max((min(l*z,h*z),z) for z in b)
            else:
                p,x=min((min(l*z,h*z),z) for z in a)
                q,y=max((max(l*z,h*z),z) for z in b)
            options.append((fp.rn(p,I),fp.rn(q,I),x,y))
        require(options[1][0]<=options[0][0] and options[1][1]>=options[0][1],"nested actions")
        records.append(tuple(options))
    return records


def evaluate(table,pattern):
    x=y=0
    for i,row in enumerate(table):
        a,b,*_=row[(pattern>>i)&1]
        x=fp.rn(x+a);y=fp.rn(y+b)
    return x,y


def frontier(entries):
    largest=None
    kept=[]
    for a,b,mask in sorted(entries,key=lambda t:(t[0],-t[1],t[2])):
        if largest is None or b>largest:
            kept.append((a,b,mask))
            largest=b
    return kept


def resolve(table,visits):
    """Return the minimum number of changed rows and a realizing row mask."""
    n=len(table)
    visits["pairs"]+=1
    x,y=evaluate(table,0)
    if x<=y:
        visits["already"]+=1
        return 0,0
    x,y=evaluate(table,(1<<n)-1)
    if x>y:
        visits["always"]+=1
        return n+1,None
    visits["programs"]+=1
    states=[[(0,0,0)]]
    for i,options in enumerate(table):
        future=[[] for _ in range(len(states)+1)]
        for fee,row in enumerate(states):
            visits["prefix_states"]+=len(row)
            for a,b,pattern in row:
                for k,(x,y,_,_) in enumerate(options):
                    u,v=fp.rn(a+x),fp.rn(b+y)
                    future[fee+k].append((u,v,pattern|(k<<i)))
        states=[frontier(row) for row in future]
        visits["width"]=max(visits["width"],max(map(len,states)))
        require(sum(map(len,states))<=1000000,"Pareto state capacity")
    for fee,row in enumerate(states):
        for a,b,pattern in row:
            if a<=b:
                require(pattern.bit_count()==fee and evaluate(table,pattern)==(a,b),"DP recovery")
                return fee,pattern
    raise ArithmeticError("lost all-row witness")


def judge(Y,U,box,m,rivals,visits):
    n=len(U)
    low=high=n+1
    witness=None
    for j in rivals:
        lower=prices(Y,U,box,m,j,False)
        fee,_=resolve(lower,visits)
        if fee>=high:continue
        low=min(low,fee)
        actual=prices(Y,U,box,m,j,True)
        upper,pattern=resolve(actual,visits)
        require(fee<=upper,"reversed interval")
        if upper<high:
            high=upper
            witness=(j,pattern)
        if high==0:break
    require(low<=high,"budget")
    return low,high,witness
