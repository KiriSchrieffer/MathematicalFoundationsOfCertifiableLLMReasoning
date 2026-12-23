"""Replay independent of the price, search, state construction and suffix optimizer.

Only the re-computation of the old comparator uses its original one-step
solver. It is not used to decide a new positive claim.
"""
from collections import Counter
from math import prod
from ..pipeline import require,signature,wire
from ..numerics import verify as v
from ..rounding.grid import AP
from ..rounding import transfer
from ..fast import engine as f,box
from ...phase3c import arithmetic as fp
from . import check

I=fp.ONE
J=I*I


def basis(c,axes,m,q):
    require(any(all(x==m for x in row) for row in axes) and len(axes[-1])==1,"target")
    scores=[[c.s[q][i][t] for t in row] for i,row in enumerate(axes)]
    M=max(map(max,scores))
    require(M==max(map(min,scores)),"moving maximum")
    H=[[fp.exp_neg(fp.rn(a-M)) for a in scores_i] for scores_i in scores]
    Z,local=v._z(c.v,axes,H,True)
    Y=[]
    E=[]
    for w,r in zip(c.O,c.r[q],strict=True):
        lo,hi=v._image(Z,w)
        Y.append((fp.rn(lo+r),fp.rn(hi+r)))
        E.append(v._project_error(Z,w,r))
    return H,local,Y,E


def unresolved(c,m,q,j,axes,data,pr,cap):
    H,local,Y,E=data
    w,u=c.U[m],c.U[j]
    delta=[t-x for t,x in zip(w,u,strict=True)]
    priceU=v._linear_error(Y,w,out=True)[0]-v._linear_error(Y,u,out=True)[1]
    intercept=(v._dot(c.r[q],delta)+priceU)*J+v._minproj(E,delta)*I
    projected=[v._dot(t,delta) for t in zip(*c.O,strict=True)]
    rows=[]
    for i,tokens in enumerate(axes):
        rows.append([(hh,v._dot(c.v[i][t],projected)*I,v._minproj(err,projected))
                for t,hh,err in zip(tokens,H[i],local[i],strict=True)])
    d1,d2=v._den(H)
    best=v._dual(rows,intercept,d1,d2,pr)
    num,den=pr
    k=len(axes)
    scale=1<<(24*(k-1))
    output=set()
    for D in {d1,d2}:
        for unit in ((1<<24)-1,(1<<24)+1):
            R=[]
            remaining=D*(intercept*den-num)*scale
            for i,row in enumerate(rows):
                power=k-max(1,i)
                multiplier=num*unit**power*(1<<(24*(k-1-power)))
                options=sorted(((h*b+D*u)*den*scale+multiplier*h,t)
                     for (h,b,u),t in zip(row,axes[i],strict=True))
                offset=options[0][0]
                R.append([(x-offset,t) for x,t in options])
                remaining+=offset
            require(best*scale*den<=remaining,"lower envelope")
            if remaining>0:continue
            stack=[((),-remaining)]
            while stack:
                prefix,budget=stack.pop()
                i=len(prefix)
                if i==k:
                    output.add(prefix)
                    if len(output)>cap:return None
                else:
                    for cost,t in R[i]:
                        if cost>budget:break
                        stack.append((prefix+(t,),budget-cost))
    require(bool(output)==(best<=0),"corner accounting")
    return sorted(output)


def lattice(a,b):
    return AP(a,b,v._minstep(a,b) if a!=b else 1<<600)


def prefix(c,m,q,j,Y,E,k):
    t,r=c.U[m][:k],c.U[j][:k]
    p=Y[:k]
    x=lattice(*v._image(p,t))
    y=lattice(*v._image(p,r))
    error=v._linear_error(p,t)[0]-v._linear_error(p,r)[1]
    delta=[a-b for a,b in zip(t,r,strict=True)]
    penalty=I*error+v._minproj(E[:k],delta)
    signal=[v._dot(r,delta) for r in zip(*c.O[:k],strict=True)]
    return x,y,signal,penalty+I*v._dot(c.r[q][:k],delta)


def previous(A,B,price,L,R):
    for a,b in zip(L,R,strict=True):
        left=AP(A.lo+a,A.hi+a,A.step)
        right=AP(B.lo+b,B.hi+b,B.step)
        price=transfer.minimum(left,right,price+a-b)[0]
        A=lattice(fp.rn(left.lo),fp.rn(left.hi))
        B=lattice(fp.rn(right.lo),fp.rn(right.hi))
    return price


def direction(c,axes,info,j,record,cap):
    H,_,Y,E=info
    q=axes[-1][0]
    m=max(map(max,axes))
    require(type(record["rival"]) is int and record["rival"]==j and type(record["calls"]) is int and
            record["calls"]>0,"competitor")
    pts=unresolved(c,m,q,j,axes,info,record["price"],cap)
    fields={"price","calls","rival","states"}
    if pts is None:
        require(set(record)==fields and record["states"] is None,"over budget")
        return
    require(set(record)==fields|{"masses","z","trace"} and signature(pts)==record["trace"],"frontier")
    mapping=Counter()
    for x in pts:
        h=[[row[symbols.index(t)]] for row,symbols,t in zip(H,axes,x,strict=True)]
        D=v._den(h)[0]
        z=[0]*len(c.O)
        for (weight,),tokens,t in zip(h,c.v,x,strict=True):
            a=fp.rn(weight*I,D)
            z=[fp.rn(old+fp.rn(a*item,I)) for old,item in zip(z,tokens[t],strict=True)]
        mapping[tuple(z)]+=1
    require(signature(sorted(mapping))==record["z"] and
            wire([mapping[z] for z in sorted(mapping)])==wire(record["masses"]) and
            type(record["states"]) is list and len(mapping)==len(record["states"]),"Z census")
    specs=[prefix(c,m,q,j,Y,E,k) for k in reversed(range(1,len(c.O)+1))] if mapping else []
    for z,entry in zip(sorted(mapping),record["states"],strict=True):
        L,R=[],[]
        require(type(entry) is list,"suffix measurements")
        for n,(solution,(a,b,proj,err)) in enumerate(zip(entry,specs,strict=True)):
            require(type(solution) is dict and set(solution)=={"floor","old","suffix"} and
                    type(solution["floor"]) is type(solution["old"]) is int,"direction format")
            lower=(v._dot(z,proj)+err+J-1)//J
            require(lower==solution["floor"],"prefix floor")
            if not n:
                require(solution["old"]==lower and solution["suffix"] is None,"no suffix")
                continue
            k=len(c.O)-n
            h=fp.rn(c.r[q][k]+fp.dot(z,c.O[k]))
            L.insert(0,fp.rn(c.U[m][k]*h,I))
            R.insert(0,fp.rn(c.U[j][k]*h,I))
            check.verify(a,b,lower,L,R,solution["suffix"])
            require(previous(a,b,lower,L,R)==solution["old"]<=solution["suffix"]["value"],"control")


def verify(w,table,record):
    require(set(record)=={"model","body"} and record["model"]==table["source"]==signature(w),"binding")
    c=v.Checker(w)
    expected=[]
    for i,g in enumerate(table["groups"]):
        axes=g["axes"]
        rival=[r["rival"] for r in g["obligations"]]
        q=axes[-1][0]
        scores=[[c.s[q][t][x] for x in row] for t,row in enumerate(axes)]
        fixed=max(map(min,scores))==max(map(max,scores))
        require(fixed==g["fixed"] and prod(map(len,axes))==g["mass"]>1 and rival,"cohort")
        if fixed:expected.append((i,axes,rival))
    for (i,axes,rival),rec in zip(expected,record["body"],strict=True):
        m=max(map(max,axes))
        cap=min(512,(4*prod(map(len,axes)))//5)
        require(set(rec)=={"group","cap","identity","directions"} and type(rec["group"]) is int and
               rec["group"]==i and type(rec["cap"]) is int and rec["cap"]==cap and
               rec["identity"]==signature([axes,rival]),"identity")
        data=basis(c,axes,m,axes[-1][0])
        for j,r in zip(rival,rec["directions"],strict=True):
            direction(c,axes,data,j,r,cap)
    return True


def population(lib,w,table):
    """Replay all implicit complement inequalities. Check every omitted rival."""
    model=f.prepare(lib,w)
    rows=[]
    for q in range(model.t.v):
        z=f.sc.enclosure(lib,model.t,q)
        payload,stats=f.propose_one(model,q,z)
        total,neg,band,count=map(int,f.replay_one(model,q,z,payload))
        require(total==stats[0] and band==stats[2],"sparse band")
        for row in payload[payload[:,3]>0].tolist():
            axes=box.axes(row,model.t.k,q)
            if prod(map(len,axes))>1:rows.append([axes,list(box.bits(row[-1]))])
    received=[[g["axes"],[r["rival"] for r in g["obligations"]]] for g in table["groups"]]
    require(wire(rows)==wire(received),"wrong candidate groups")
    return len(rows)
