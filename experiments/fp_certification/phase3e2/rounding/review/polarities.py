"""Independent sign, scale and same-input checks of polar.py and zproof.py.

Synthetic arrays only. Prices are verified by the frozen active-slope check,
with the entire branch-dependent intercept put in one coefficient table.
"""
from .runtime import receipt,digest,HERE
from . import exact,propagation,boost_audit
from .. import polar,zproof
from ...numerics import signed,verify
from ....phase3d2 import half
from ....phase3d2.test_half import all_cells
from ....phase3c import small
from .... import preflight as ref
from itertools import product
from collections import Counter
from fractions import Fraction as F
from argparse import ArgumentParser
from pathlib import Path

I=1<<149
J=I**2
U=I>>23


def need(condition,why):
    if not condition:
        raise ArithmeticError(why)


def dot(x,y):
    return sum(v*w for v,w in zip(x,y,strict=True))


def outer(bounds,weights):
    return sum(min(a*w,b*w) for (a,b),w in zip(bounds,weights,strict=True))


def combine(old,new):
    return (max(old[0],new[0]),min(old[1],new[1]))


def readout(Y,u):
    # Endpoints on a sign-selected direct dot; offsets via nearest-center LP.
    low,high=(verify._image(Y[:-1],u[:-1]))
    pa,pb=sorted(ref.rn(v*u[-1],I) for v in Y[-1])
    raw=propagation.make_add((low,high),(pa,pb))
    a,b,h=boost_audit.without_last(Y,u)
    return raw,a,b,h


def cost(Y,m,j):
    a,l,_,u=readout(Y,m)
    b,_,h,v=readout(Y,j)
    def threshold(left,right):
        result=exact.maximum_tie(left,right)
        return I*max(0,0 if result is None else result[0])
    return dict(pre=l-h,rad=u+v,joint=threshold(a,b),plain=threshold((*a[:2],1),(*b[:2],1)))


def independent_form(base,info,selected,which,idx,axes):
    q=info["q"]
    Z0,errors=verify._z(base.v,axes,info["h"],True)
    def column(a,z):
        w=base.O[a]
        skip=base.r[q][a]
        low,high=verify._image(z,w)
        x=(ref.rn(low+skip),ref.rn(high+skip))
        return x,verify._project_error(z,w,skip)
    Y,ry=map(list,zip(*(column(i,Z0) for i in range(len(Z0)))))
    if selected is None:
        return Z0,Y,ry,errors
    h=info["h"].copy()
    h[selected]=[h[selected][idx]]
    live=list(axes)
    live[selected]=[axes[selected][idx]]
    narrowed=verify._z(base.v,live,h,True)[0]
    Z=[combine(a,b) for a,b in zip(Z0,narrowed,strict=True)]
    for i in which:
        current,err=column(i,Z)
        Y[i]=combine(Y[i],current)
        ry[i]=combine(ry[i],err)
    return Z,Y,ry,errors


def check_direction(base,ctx,j,budget,policy,stats,examples=False):
    axes=ctx["axes"]
    info=ctx["info"]
    m,q=info["m"],info["q"]
    main=polar.solve(base,ctx,j,budget,policy)
    alt=zproof.solve(base,ctx,j,budget,policy)
    anchor,cols=main["axis"],main["columns"]
    need(anchor==alt["anchor"] and cols==alt["columns"] and len(cols)==budget<len(base.O),
         "conditioning mismatch")
    u,v=base.U[m],base.U[j]
    direction=[a-b for a,b in zip(u,v)]
    vector=[dot(row,direction) for row in base.matrix]
    Z,Y,E,errors=independent_form(base,info,None,[],0,axes)
    global_cost=cost(Y,u,v)
    need(main["global_phase"]==global_cost and Z==ctx["z"] and Y==ctx["y"] and E==ctx["ry"],
         "common part")
    read=dot(base.r[q],direction)*J
    def intercept(ry,pre,fee):
        return read+outer(ry,direction)*I+(pre-fee)*J
    intercepts=[]
    penalties=[]
    local_data=[]
    stats["directions"]+=1
    for i in range(len(axes[anchor])):
        stats["conditional_options"]+=1
        z,y,ry,_=independent_form(base,info,anchor,cols,i,axes)
        direct=zproof.direct(base,ctx,j,anchor,cols,i)
        local=cost(y,u,v)
        before=main["options"][i]
        need(direct==alt["records"][i] and direct["box"]==local,"phase")
        # Rebuild with physical rational units at every layer, no hidden I shift.
        pre=(F(dot(base.r[q],direction),I**2)+F(outer(z,vector),I**3)+
             F(outer(ry,direction),I**3)+F(local["pre"],I**2))
        need(direct["pre"]==pre*I**4 and direct["ceil_grid"]==-((-pre*I)//1),"z raw units")
        for label,charge in (("rounded","rad"),("phase","joint"),("plain","plain")):
            need(direct[label]==(pre-F(local[charge],J))*I**4,"z gap units")
        e=max(global_cost["pre"],local["pre"])
        h=min(global_cost["rad"],local["rad"])
        t=min(global_cost["joint"],local["joint"])
        w=min(global_cost["plain"],local["plain"])
        need((before["pre"],before["rad"],before["cap"],before["continuous"])==(e,h,t,w),
             "phase intersection")
        need(before["gain"]==(outer(ry,direction)-outer(E,direction))*I,"projection scale")
        p=global_cost
        # An independent calculation of the *whole* local intercept.
        intercepts.append(dict(S=intercept(E,p["pre"],p["rad"]),O=intercept(ry,p["pre"],p["rad"]),
                     signed=intercept(ry,e,h),phase=intercept(ry,e,t),continuous=intercept(ry,e,w),
                     no_output_error_update=intercept(ry,p["pre"],t),no_O_error_update=intercept(E,e,t),
                     pooled=intercept(E,p["pre"],p["joint"])))
        penalties.append(dict(phase=t,continuous=w,no_output_error_update=t,no_O_error_update=t,pooled=p["joint"]))
        local_data.append((z,y,ry,direct))
    for label,claim in main["results"].items():
        layers=[]
        for pos,opts in enumerate(axes):
            group=[]
            for index,(token,h,err) in enumerate(zip(opts,info["h"][pos],errors[pos],strict=True)):
                c=outer(err,vector)
                if pos==anchor:
                    c+=intercepts[index][label]
                group.append((h,dot(base.v[pos][token],vector)*I,c))
            layers.append(group)
        value=verify._dual(layers,0,info["dmin"],info["dmax"],claim["lambda_pair"])
        need(value==F(*claim["bound"]) and (value>0)==claim["positive"] and
             (value*(1<<40))//I**5==claim["floor40"],"independent value or sign")
        stats["prices"]+=1

    for x in product(*axes):
        D=ref.total([info["h"][k][axes[k].index(token)] for k,token in enumerate(x)])
        p=[ref.rn(info["h"][k][axes[k].index(token)]*I,D) for k,token in enumerate(x)]
        z=ref.linear(p,[base.v[k][token] for k,token in enumerate(x)])
        y=ref.add(base.r[q],ref.linear(z,base.matrix))
        raw=boost_audit.raw(y,u)-boost_audit.raw(y,v)
        outcome=ref.dot(y,u)-ref.dot(y,v)
        branch=axes[anchor].index(x[anchor])
        zz,yy,ry,direct=local_data[branch]
        need(all(l<=value<=r for (l,r),value in zip(zz,z)) and
             all(l<=value<=r for (l,r),value in zip(yy,y)),"conditional image")
        need(all(l<=v0*I-skip*I-dot(z,col)<=r for (l,r),v0,skip,col in
                 zip(ry,y,base.r[q],base.O,strict=True)),"O errors")
        need(direct["pre"]<=raw*I**3 and direct["ceil_grid"]<=raw,"z pre-addition")
        need(direct["rounded"]<=outcome*I**3,"z rounded")
        for label,field in (("phase","joint"),("plain","plain")):
            fee=direct["box"][field]
            need(direct[label]<=(raw*I-fee)*J and (direct[label]<=0 or outcome>0),"z sign")
        for label,claim in main["results"].items():
            amount=F(*claim["bound"])
            if label in penalties[branch]:
                cap=penalties[branch][label]
                need(amount<=D*(raw*I-cap)*J and (amount<=0 or outcome>0),"phase sign")
            else:
                need(amount<=D*outcome*I**3,"old signed gap")
        stats["path_directions"]+=1
        stats["z_phase_exceeds_true_gap"]+=int(direct["phase"]>outcome*I**3)
        stats["polar_phase_exceeds_true_gap"]+=int(F(*main["results"]["phase"]["bound"])>outcome*D*I**3)
        stats["z_positive"]+=int(direct["phase"]>0)
        stats["polar_positive"]+=int(main["results"]["phase"]["positive"])
    for k in ("pre","phase","plain","rounded"):
        need(alt["bounds"][k]==min(t[k] for t in alt["records"]),"conditional minimum")
    if examples:
        return main,alt


def audit():
    stats=Counter()
    for d in range(2,33):
        w=small.synthetic(3,2,d,d%5)[0]
        w["Q"]=[[I*int(i==1 and j==0) for j in range(d)] for i in range(d)]
        w["K"]=[[I*int(i==0 and j==0) for j in range(d)] for i in range(d)]
        w["P"]=[[0]*d,[0]*d]
        w["E"][0][0],w["E"][1][0],w["E"][2][0],w["E"][2][1]=-I,-2*I,0,I
        a=[[0,1],[2]]
        h=half.Bound(w)
        ctx=signed.make(h,a,h.envelope(a))
        stats["models"]+=1
        stats["variable_denominator"]+=int(ctx["info"]["dmin"]!=ctx["info"]["dmax"])
        for policy,budget in (("span",0),("span",d//2),("prefix",d-1),("reverse",d-1)):
            check_direction(h,ctx,d%2,budget,policy,stats)
    for shape in ((3,3,3),(4,3,2),(3,4,4)):
        for rep in (0,1):
            w=small.synthetic(*shape,rep)[0]
            h=half.Bound(w)
            stats["models"]+=1
            for a in all_cells(h):
                if not any(len(v)>1 for v in a):
                    continue
                ctx=signed.make(h,a,h.envelope(a))
                for j in range(len(h.U)):
                    if j!=ctx["info"]["m"]:
                        check_direction(h,ctx,j,len(h.O)//2,"span",stats)
    return dict(stats)


def separation():
    w=propagation.weights("transfer_advantage")
    w["E"][1][0]=5*I//2+2*U
    w["U"][1]=[-U//4,-U//4,9*U//4]
    base=half.Bound(w)
    a=[[0,1],[2]]
    ctx=signed.make(base,a,base.envelope(a))
    h,z=check_direction(base,ctx,0,1,"span",Counter(),True)
    pscore={k:str(F(*v["bound"])/(2*U*I**4)) for k,v in h["results"].items()}
    zscore={k:str(F(v,U*I**3)) for k,v in z["bounds"].items()}
    actual=[]
    for x in product(*a):
        y=ref.forward(w,x)
        actual.append(str(F(y[2]-y[0],U)))
    need(actual==["2","2"] and pscore["phase"]==zscore["phase"]=="5/2","phase separation")
    return dict(unit="ULP=2^-23. Divide the polar weighted score by D=2 first.",
                truth=actual,zproof=zscore,polar=pscore,weights=w)


def main():
    c=ArgumentParser()
    c.add_argument("--write",action="store_true")
    args=c.parse_args()
    paths=[Path(__file__),HERE/"runtime.py",*(Path(m.__file__) for m in
           (polar,zproof,signed,verify,half,small,ref,exact,propagation,boost_audit))]
    src=digest(paths)
    report=dict(sources=src,results=audit(),separation=separation())
    need(digest(paths)==src,"changed source")
    receipt("polarities.json",report,args.write)
    print(report["results"],report["separation"]["polar"])


if __name__=="__main__":
    main()
