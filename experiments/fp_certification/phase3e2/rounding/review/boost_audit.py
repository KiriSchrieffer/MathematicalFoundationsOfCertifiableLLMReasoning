"""Audit the dual's pre-addition units and sign on fresh synthetic inputs only."""
from .runtime import receipt,digest,HERE
from . import product as common,product_check as product_reference,propagation
from .. import cells,transfer
from ...numerics import verify,signed,dual
from ....phase3d2 import half
from ....phase3d2.test_half import all_cells
from ....phase3c import small
from .... import preflight as ref
from collections import Counter
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from math import prod
from fractions import Fraction as F

I=1<<149
J=I**2


def need(state,why):
    if not state:
        raise ArithmeticError(why)


def project(x,w):
    return sum(min(a*t,b*t) for (a,b),t in zip(x,w,strict=True))


def inner(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def without_last(Y,col):
    """Build the signed pre-addition errors directly. Never subtract a final radius."""
    left=right=error_l=error_h=0
    for i,((l,h),u) in enumerate(zip(Y,col,strict=True)):
        (a,b),(p,q)=verify._multiply(l,h,u)
        error_l+=p
        error_h+=q
        if i+1==len(Y):
            mag=max(abs(left+a),abs(right+b))
            return error_l,error_h,verify._H(mag*I)
        if i:
            e,g=verify.add_error(left,right,a,b)
            error_l+=e
            error_h+=g
        left,right=ref.rn(left+a),ref.rn(right+b)
    raise ValueError("empty projection")


def independently(base,context,j,statistics):
    info=context["info"]
    q,m=info["q"],info["m"]
    axes=context["axes"]
    h=info["h"]
    sz,residuals=verify._z(base.v,axes,h,True)
    need(sz==context["z"],"z")
    oy=[verify._project_error(sz,col,skip) for col,skip in zip(base.O,base.r[q],strict=True)]
    need(oy==context["ry"],"projection errors")
    delta=[x-y for x,y in zip(base.U[m],base.U[j])]
    hidden=[inner(row,delta) for row in base.matrix]
    l,r,u=without_last(context["y"],base.U[m])
    x,y,v=without_last(context["y"],base.U[j])
    alpha=(inner(base.r[q],delta)+l-y)*J+project(oy,delta)*I
    anchor,cols=signed.select(base,context,j,len(hidden)//2)
    bounds=[]
    for axis in (None,anchor) if anchor is not None else (None,):
        layers=[]
        for i,opts in enumerate(axes):
            layer=[]
            for t,w,err in zip(opts,h[i],residuals[i],strict=True):
                c=project(err,hidden)
                if i==axis:
                    restricted=list(axes)
                    factors=list(h)
                    restricted[i]=[t]
                    factors[i]=[w]
                    z,_=verify._z(base.v,restricted,factors,True)
                    for idx in cols:
                        more=verify._project_error(z,base.O[idx],base.r[q][idx])
                        increase=min(vv*delta[idx] for vv in more)-min(vv*delta[idx] for vv in oy[idx])
                        c+=max(0,increase)*I
                layer.append((w,inner(base.v[i][t],hidden)*I,c))
            layers.append(layer)
        parent,a=signed.terms(base,context,j) if axis is None else (
                       signed.focused_terms(base,context,j,axis,cols))
        need(layers==parent and alpha==a+(u+v)*J,"removed radii, slots or orientation")
        dl,dh=info["dmin"],info["dmax"]
        result=dual.solve(layers,alpha,dl,dh,base.ends,base.scale)
        price=result.multiplier
        value=verify._dual(layers,alpha,dl,dh,[price.numerator,price.denominator])
        need(value==result.value,"dual minimum")
        lower=min(value/(d*I**3) for d in (dl,dh))
        raw=-((-lower.numerator)//lower.denominator)
        need(raw-1<lower<=raw,"directed ceiling")
        statistics["negative_pre_dual" if value<0 else "nonnegative_pre_dual"]+=1
        statistics["nontrivial_ceiling"]+=int(raw!=lower)
        bounds.append(raw)
    return max(bounds)


def strengthened(Y,m,j,additional=None):
    prev=[(0,0),(0,0)]
    lower=0
    for k,(y,u,v) in enumerate(zip(Y,m,j,strict=True)):
        proof=common.prove_product(*y,u,v)
        need(product_reference.verify_product(*y,u,v,proof),"common product")
        mul=[tuple(sorted((ref.rn(y[0]*c,I),ref.rn(y[1]*c,I)))) for c in (u,v)]
        a,b=(propagation.make_add(x,y) for x,y in zip(prev,mul,strict=True))
        pre=lower+proof.value
        if additional is not None and k+1==len(Y):
            pre=max(pre,additional)
        lower=pre if not k else propagation.exact.minimum(a,b,pre)[0]
        prev=[(ref.rn(x),ref.rn(y)) for x,y,h in (a,b)]
    return lower


def y_vector(w,x):
    parts=[ref.add(w["E"][t],p) for t,p in zip(x,w["P"],strict=True)]
    q=ref.linear(parts[-1],w["Q"])
    scale=ref.sqrt_int(len(q))
    scores=[ref.rn(ref.dot(q,ref.linear(z,w["K"]))*I,scale) for z in parts]
    h=[ref.exp_negative(ref.rn(t-max(scores))) for t in scores]
    denominator=ref.total(h)
    p=[ref.rn(t*I,denominator) for t in h]
    z=ref.linear(p,[ref.linear(y,w["V"]) for y in parts])
    return ref.add(parts[-1],ref.linear(z,w["O"]))


def raw(y,u):
    return ref.dot(y[:-1],u[:-1])+ref.rn(y[-1]*u[-1],I)


def audit(w,counts):
    base=half.Bound(w)
    counts["models"]+=1
    for axes in all_cells(base):
        info=base.envelope(axes)
        context=signed.make(base,axes,info)
        m=info["m"]
        cell=[y_vector(w,x) for x in product(*axes)]
        counts["cells"]+=1
        counts["points"]+=len(cell)
        counts["multi"]+=int(len(cell)>1)
        for j in range(len(base.U)):
            if j==m:
                continue
            u,v=base.U[m],base.U[j]
            addition=cells.stronger(base,context,j)
            need(independently(base,context,j,counts)==addition,"pre-addition dual")
            source=context["y"]
            simple=transfer.bound(source,u,v)
            extra=transfer.bound(source,u,v,stronger=addition)
            exact= strengthened(source,u,v,addition)
            need(exact>=extra["gap"]>=simple["gap"],"same-box ordering")
            counts["directions"]+=1
            counts["raw_improvement"]+=int(addition>simple["pre"])
            counts["final_improvement"]+=int(extra["gap"]>simple["gap"])
            counts["common_strict"]+=int(exact>extra["gap"])
            for y in cell:
                need(all(a<=p<=b for p,(a,b) in zip(y,source)),"outside Y")
                x,z=raw(y,u),raw(y,v)
                need(x-z>=max(simple["pre"],addition),"invalid pre-addition lower")
                need(ref.rn(x)-ref.rn(z)>=exact,"invalid final lower")
                counts["input_directions"]+=1


def limitation():
    I=1<<149
    U=I>>23
    y=[(I,I+U),(I,I)]
    examples=[]
    for m,j in [([I+2*U,0],[I+U,0]),([7*I//4,-U//2],[7*I//4-U,-U//2])]:
        actual=[ref.dot((x,I),m)-ref.dot((x,I),j) for x in (I,I+U)]
        d=transfer.bound(y,m,j)["gap"]
        shared=strengthened(y,m,j)
        examples.append(dict(actual=actual,ordinary=d,exact_products=shared))
    need(examples[0]==dict(actual=[U,U],ordinary=0,exact_products=U),"selected exact event")
    need(examples[1]==dict(actual=[2*U,2*U],ordinary=0,exact_products=0),"addition limitation")
    return examples


def main():
    p=ArgumentParser()
    p.add_argument("--write",action="store_true")
    opt=p.parse_args()
    paths=[Path(__file__),HERE/"runtime.py",*(Path(m.__file__) for m in (
      cells,transfer,common,product_reference,propagation,verify,signed,dual,half,ref,small))]
    source=digest(paths)
    counts=Counter()
    for shape in ((3,2,2),(3,3,3),(4,3,4),(4,4,2)):
        for r in (0,1,4):
            audit(small.synthetic(*shape,r)[0],counts)
    for key in ("transfer_advantage","shared_projection_advantage","abstract_gap"):
        audit(propagation.weights(key),counts)
    need(digest(paths)==source,"source changes")
    receipt("boost.json",dict(sources=source,counters=counts,limits=limitation()),opt.write)
    print(counts)


if __name__=="__main__":
    main()
