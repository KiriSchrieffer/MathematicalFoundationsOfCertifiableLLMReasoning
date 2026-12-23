"""Paired, unrefined multi-input boxes. Rebuilt from weights, no F0 input."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path
from time import perf_counter
import numpy as np
from ..fast import engine as fast,box
from ..numerics import numeric,prefix,terminal,signed,dual,controls
from ..pipeline import wire,require,write,signature
from ...phase3c import arithmetic as fp
from ...phase3d2 import half
from .transfer import bound
from .grid import maximum_tie,strict

I=fp.ONE
J=I*I
HERE=Path(__file__).resolve().parent


def tables(lib,w):
    model=fast.prepare(lib,w)
    t=model.t
    cells=[]
    counts=Counter()
    prep=perf_counter()
    for q in range(t.v):
        z=fast.sc.enclosure(lib,t,q)
        rows,report=fast.propose_one(model,q,z)
        counts["total"]+=int(report[0])
        counts["band"]+=int(report[2])
        for row in rows[rows[:,3]!=0].tolist():
            axes=box.axes(row,t.k,q)
            mass=prod(map(len,axes))
            if mass==1:
                counts["singletons"]+=1
                continue
            counts["multiple"]+=mass
            counts["blocks"]+=1
            cells.append((axes,list(box.bits(row[-1]))))
    require(counts["singletons"]+counts["multiple"]==counts["band"],"band census")
    return model,cells,dict(counts)


def stronger(base,ctx,j):
    """Omit the last RN in the two signed formulations. Return gap in grid units."""
    y=ctx["y"]
    info=ctx["info"]
    m=info["m"]
    adjustment=0
    for u in (base.U[m],base.U[j]):
        l,r=prefix.column(y,u).before[-1]
        adjustment+=half.half(max(-l,r))*J
    anchor,columns=signed.select(base,ctx,j,len(y)//2)
    variants=[signed.terms(base,ctx,j)]
    if anchor is not None:variants.append(signed.focused_terms(base,ctx,j,anchor,columns))
    result=[]
    for layers,alpha in variants:
        raw=dual.solve(layers,alpha+adjustment,info["dmin"],info["dmax"],base.ends,base.scale)
        q=info["dmax"] if raw.value>=0 else info["dmin"]
        g=-((-raw.value)//(I**3*q))
        result.append(int(g))
    return max(result)


def verdict(Y,c1,c2,extra=None):
    a,b=prefix.column(Y,c1),prefix.column(Y,c2)
    basic=prefix.compare(Y,c1,c2,a,b)
    old=max(basic[x] for x in ("box","prefix","lattice"))
    end=prefix.endpoint_gap(a,b)
    new=bound(Y,c1,c2)
    g=new["gap"]
    require(g*I>=max(end,old),"old dominates unexpectedly")
    m=new["left"]
    n=new["right"]
    gap_orig=bound(Y,c1,c2,final=False)
    margin=strong_gap=max(new["pre"],extra if extra is not None else new["pre"])
    lifted=bound(Y,c1,c2,stronger=margin)["gap"]
    require(lifted>=g,"additional guaranteed gap incompatible")
    require(strict(new["pre"],m,n)["proves"]==(g>0) and
            strict(strong_gap,m,n)["proves"]==(lifted>0),"midpoint route")
    data=dict(prefix_exact_units298=old,endpoint=end//I,R=g,boost=lifted,
         no_ap=bound(Y,c1,c2,lattice=False)["gap"],
         no_product=bound(Y,c1,c2,product=False)["gap"],
         no_sum=bound(Y,c1,c2,addition=False)["gap"],
         no_common=bound(Y,c1,c2,common=False)["gap"],
         no_final=gap_orig["gap"],raw=new["pre"],extra=extra,visits=new["visits"])
    require(data["no_common"]==data["endpoint"],"uncoupled endpoint limit")
    return data


def inspect(w,base,num,relative,axes,competitors):
    m=max(map(max,axes));q=axes[-1][0]
    S=[[s[t] for t in opts] for s,opts in zip(base.s[q],axes,strict=True)]
    fixed=max(map(min,S))==max(map(max,S))
    available=("endpoint","prefix","R","boost","no_ap","no_product","no_sum","no_common","no_final")
    result=[]
    start=perf_counter()
    if fixed:
        info=base.envelope(axes)
        ctx=signed.make(base,axes,info)
        Y=ctx["y"]
        y0=info["y"]
        h=base.prove(axes,competitors)
        rel=relative.prove(axes,competitors)
        n=num.prove(axes,competitors)
    else:
        Y=terminal._box(w,(base.r,base.s,base.v),axes)
        y0=Y
    prepare=perf_counter()
    for i,j in enumerate(competitors):
        add=stronger(base,ctx,j) if fixed else None
        record=verdict(Y,base.U[m],base.U[j],add)
        record["R_base"]=bound(y0,base.U[m],base.U[j])["gap"]
        record["R_reverse"]=bound(Y,base.U[j],base.U[m])["gap"]
        require(record["R_reverse"]+record["R"]<=0,"opposite directions")
        decisions=dict(prefix=record["prefix_exact_units298"]>0)
        for name in (*available,"R_base"):
            if name!="prefix":decisions[name]=record[name]>0
        if fixed:
            record.update(H40=h[i]["weighted"],mixed40=rel[i]["weighted"],N40=n[i]["weighted"])
            decisions.update(H=record["H40"]>0,mixed=record["mixed40"]>0,N=record["N40"]>0)
            decisions["H_or_N"]=decisions["H"] or decisions["N"]
            decisions["prior"]=decisions["H_or_N"] or decisions["endpoint"]
            decisions["best"]=decisions["prior"] or decisions["boost"]
        result.append(dict(rival=j,terms=record,yes=decisions))
    end=perf_counter()
    flags={name:all(rec["yes"][name] for rec in result) for name in result[0]["yes"]}
    reverse=any(rec["terms"]["R_reverse"]>0 for rec in result)
    require(not reverse or not any(flags.values()),"two opposite proofs")
    return dict(axes=axes,mass=prod(map(len,axes)),fixed=fixed,directions=result,yes=flags,reverse=reverse,
                changed_y=Y!=y0,other_s=prepare-start,compare_s=end-prepare)


def compute(lib,w):
    start=perf_counter()
    model,cells,counters=tables(lib,w)
    output=[]
    setup=perf_counter()
    if cells:
        fp.exp_neg.cache_clear()
        base=half.Bound(w)
        require((base.r,base.s,base.v)==model.front,"front mismatch")
        relative=controls._proxy(base)
        num=numeric.Numeric(w,bound=base)
        for axes,rivals in cells:
            output.append(inspect(w,base,num,relative,axes,rivals))
    return dict(weights=signature(w),counts=counters,groups=output,setup_s=setup-start,
                through_s=perf_counter()-start)


def seal(path,lib,w):
    answer=compute(lib,w)
    write(path,wire(answer))
    return answer


def audit(w,record):
    """Reference arithmetic only after all decisions for this model are committed."""
    require(signature(w)==record["weights"],"wrong model")
    counts=Counter()
    seen=set()
    for group in record["groups"]:
        valid=True
        invalid=True
        for x in product(*group["axes"]):
            require(x not in seen,"overlap")
            seen.add(x)
            y=fp.forward(w,x)
            m=max(x)
            real=min(y[m]-y[j] for j in range(len(y)) if j!=m)
            valid&=real>0
            invalid&=real<0
            counts["visited"]+=1
            counts["positive"]+=int(real>0)
            counts["ties"]+=int(real==0)
            for item in group["directions"]:
                j=item["rival"]
                gap=y[m]-y[j]
                data=item["terms"]
                for key in ("R","R_base","boost","endpoint","no_ap","no_product","no_sum","no_final"):
                    require(data[key]<=gap,"unsound lower "+key)
                require(data["R_reverse"]<=-gap,"unsound upper")
                require(not any(item["yes"].values()) or gap>0,"misclassified pair")
        count="fixed" if group["fixed"] else "vary"
        require(valid or not any(group["yes"].values()),"misclassified box")
        require(invalid or not group["reverse"],"incorrect opposite box")
        counts[count+"_groups"]+=1
        counts[count+"_area"]+=group["mass"]
        counts[count+"_pure"]+=int(valid)
        counts[count+"_reverse"]+=int(group["reverse"])
        for name,passed in group["yes"].items():
            if passed:
                counts[count+"_pass_"+name]+=1
                counts[count+"_size_"+name]+=group["mass"]
        for key in ("endpoint","prefix","no_ap","no_product","no_sum","no_final","H","N","H_or_N","R","prior"):
            if key in group["yes"]:
                counts[count+"_boost_over_"+key]+=int(group["yes"]["boost"] and not group["yes"][key])
                counts[count+"_boost_under_"+key]+=int(not group["yes"]["boost"] and group["yes"][key])
        for item in group["directions"]:
            d=item["terms"]
            counts[count+"_rivals"]+=1
            counts[count+"_tighter_than_both"]+=int(d["R"]*I>max(d["endpoint"]*I,d["prefix_exact_units298"]))
    require(counts["visited"]==record["counts"].get("multiple",0),"cardinality")
    return dict(counts)
