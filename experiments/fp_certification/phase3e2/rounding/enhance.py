"""Cross-layer tests on a frozen family of multi-input S1 boxes.

The local arguments are independent of the full graph audit. Stopping,
eligibility, conditionings and all failures are saved before the latter.
"""
from collections import Counter
from fractions import Fraction
from time import perf_counter
from itertools import product
import numpy as np
from math import prod
from hashlib import sha256
from . import polar,zproof,cells,transfer
from .review import product as precise,product_check
from ..numerics import numeric,signed,terminal,controls
from ..pipeline import wire,require,write,signature
from ...phase3c import arithmetic as fp
from ...phase3d2 import half

I=fp.ONE
J=I**2
CONFIGS=(("global",0),("span",0),("span",16),("span",31),("prefix",16),("prefix",31))


def exact_projection(Y,m,j,stronger=None):
    """Tighten each product from its two progressions to the same hidden input."""
    target=rival=(0,0)
    floor=0
    witnesses=[]
    for i,((l,h),a,b) in enumerate(zip(Y,m,j,strict=True)):
        proof=precise.prove_product(l,h,a,b)
        require(product_check.verify_product(l,h,a,b,proof),"product witness")
        witnesses.append([proof.value,proof.witness])
        floor+=proof.value
        f=transfer.times((l,h),a)
        g=transfer.times((l,h),b)
        left=transfer.plus(target,transfer.rounded(f,I))
        right=transfer.plus(rival,transfer.rounded(g,I))
        if i+1==len(Y) and stronger is not None:floor=max(floor,stronger)
        if i:floor=transfer.minimum(left,right,floor)[0]
        if i+1<len(Y):
            target=transfer.rounded(left,1)
            rival=transfer.rounded(right,1)
    return dict(gap=floor,witnesses=witnesses)


def compare(w,base,num,relative,axes,rivals):
    old=cells.inspect(w,base,num,relative,axes,rivals)
    m=max(map(max,axes))
    if old["fixed"]:
        ctx=signed.make(base,axes,base.envelope(axes))
        Y=ctx["y"]
    else:
        Y=terminal._box(w,(base.r,base.s,base.v),axes)
        ctx=None
    outcomes=[]
    for prior in old["directions"]:
        at=perf_counter()
        j=prior["rival"]
        terms=prior["terms"]
        exact=exact_projection(Y,base.U[m],base.U[j])
        upgraded=exact_projection(Y,base.U[m],base.U[j],terms["extra"]) if old["fixed"] else exact
        require(exact["gap"]>=terms["R"] and upgraded["gap"]>=max(exact["gap"],terms["boost"]),
                "exact common-variable transfer did not dominate")
        signs=dict(prior["yes"],aligned=exact["gap"]>0,aligned_extra=upgraded["gap"]>0)
        measured=dict(aligned=perf_counter()-at)
        variants={}
        if old["fixed"]:
            for policy,count in CONFIGS:
                name=policy+str(count)
                tic=perf_counter()
                Z=zproof.solve(base,ctx,j,count,policy)
                measured["z_"+name]=perf_counter()-tic
                data=dict(z=Z)
                for method in ("phase","rounded","plain"):
                    signs["Z_"+name+"_"+method]=Z["bounds"][method]>0
                if policy!="global":
                    tic=perf_counter()
                    norm=polar.solve(base,ctx,j,count,policy)
                    measured["dual_"+name]=perf_counter()-tic
                    data["multiplier"]=norm
                    for method,z in norm["results"].items():
                        signs["W_"+name+"_"+method]=z["positive"]
                variants[name]=data
            reference=signs["prior"]
            signs["aggregate0"]=reference or signs["aligned_extra"] or signs["Z_global0_phase"]
            signs["aggregate16"]=signs["aggregate0"] or signs["Z_span16_phase"] or signs["W_span16_phase"]
            signs["aggregate31"]=signs["aggregate16"] or signs["Z_prefix31_phase"] or signs["W_prefix31_phase"]
            signs["aggregate31_half"]=reference or signs["Z_span16_rounded"] or signs["W_span16_signed"] or \
                signs["Z_prefix31_rounded"] or signs["W_prefix31_signed"]
            for key,ztest,wtest in (("without_bins","rounded","signed"),("without_phase","plain","continuous")):
                signs[key]=reference or signs["aligned_extra"] or signs["Z_global0_"+ztest] or any(
                      signs["Z_"+name+"_"+ztest] or signs["W_"+name+"_"+wtest]
                      for name in ("span16","prefix31"))
                require(not signs[key] or signs["aggregate31"],"inconsistent aggregate")
        outcomes.append(dict(rival=j,old=terms,yes=signs,exact=exact,enhanced_gap=upgraded["gap"],
                            seconds=measured,variants=variants))
    decisions={method:all(d["yes"][method] for d in outcomes) for method in outcomes[0]["yes"]}
    return dict(axes=axes,fixed=old["fixed"],mass=old["mass"],obligations=outcomes,votes=decisions,
                free_axes=sum(len(x)>1 for x in axes),seconds=old["other_s"]+old["compare_s"])


def generate(lib,w):
    start=perf_counter()
    model,pool,statistics=cells.tables(lib,w)
    eligible=perf_counter()
    records=[]
    if pool:
        fp.exp_neg.cache_clear()
        base=half.Bound(w)
        require(model.front==(base.r,base.s,base.v),"front mismatch")
        num=numeric.Numeric(w,bound=base)
        mixed=controls._proxy(base)
        for block,rivals in pool:
            records.append(compare(w,base,num,mixed,block,rivals))
    return dict(source=signature(w),statistics=statistics,groups=records,prepare_s=eligible-start,
                all_s=perf_counter()-start)


def stages(w,front,x):
    """Post-seal direct ordered graph with unrounded last addition for each column."""
    residual,scores,values=front
    q=x[-1]
    s=[a[t] for a,t in zip(scores[q],x,strict=True)]
    weights=[fp.exp_neg(fp.rn(v-max(s))) for v in s]
    D=0
    for h in weights:D=fp.rn(D+h)
    choice=[fp.rn(h*I,D) for h in weights]
    z=fp.linear(choice,[A[t] for A,t in zip(values,x,strict=True)])
    y=fp.add(residual[q],fp.linear(z,w["O"]))
    raw=[]
    for col in zip(*w["U"],strict=True):
        total=0
        for i,(weight,operand) in enumerate(zip(col,y,strict=True)):
            total+=fp.rn(weight*operand,I)
            if i+1<len(y):total=fp.rn(total)
        raw.append(total)
    return D,y,raw,[fp.rn(g) for g in raw]


def numerator(v):
    a,b=v["bound"]
    return Fraction(a,b)


def audit_direction(d,settings,x,raw,gap,D):
    # Here raw is the exact before-final target-minus-rival addition
    # difference, gap is the binary32 result, both in units of I^-1.
    terms=d["old"]
    for key in ("R","R_base","endpoint","boost","no_ap","no_product","no_sum","no_common","no_final"):
        require(terms[key]<=gap,key+" exceeded actual gap")
    require(terms["prefix_exact_units298"]<=gap*I and terms["R_reverse"]<=-gap,"other intervals")
    require(terms["raw"]<=raw and (terms["extra"] is None or terms["extra"]<=raw),"pre-add bound")
    require(d["exact"]["gap"]<=gap and d["enhanced_gap"]<=gap,"exact-stage claim")
    for key,data in d["variants"].items():
        record=data["z"]
        a=record["anchor"]
        idx=0 if a is None else settings[a].index(x[a])
        entry=record["records"][idx]
        require(entry["pre"]<=raw*I**3 and entry["rounded"]<=gap*I**3,"wrong Z margin")
        require(entry["phase"]<=(raw*I-entry["box"]["joint"])*J,"wrong Z common bin")
        require(entry["plain"]<=(raw*I-entry["box"]["plain"])*J,"wrong Z continuous")
        if a is None:continue
        polar0=data["multiplier"]
        slot=polar0["options"][idx]
        for name,mark in polar0["results"].items():
            if name in ("S","O","signed"):
                require(numerator(mark)<=D*gap*I**3,"wrong weighted gap")
            else:
                cap=slot["continuous"] if name=="continuous" else (
                    polar0["global_phase"]["joint"] if name=="pooled" else slot["cap"])
                require(numerator(mark)<=D*(raw*I-cap)*J,"invalid weighted classification margin")
    require(not any(d["yes"].values()) or gap>0,"false positive individual direction")


def audit(w,record,failed=None):
    require(signature(w)==record["source"],"weight mismatch")
    front=fp.front(w)
    v=len(w["E"])
    seen=set()
    counts=Counter()
    timings=Counter()
    examples=[]
    for number,g in enumerate(record["groups"]):
        pos=neg=0
        smallest=None
        for x in product(*g["axes"]):
            ident=0
            for t in x:ident=ident*v+t
            require(ident not in seen,"overlap")
            seen.add(ident)
            D,y,raw,logits=stages(w,front,x)
            m=max(x)
            sign=min(logits[m]-z for j,z in enumerate(logits) if j!=m)
            sign_reference=fp.forward(w,x)
            require(logits==sign_reference,"independent ordered graph")
            if failed is not None:
                idx=int(np.searchsorted(failed,ident))
                inside=idx<len(failed) and int(failed[idx])==ident
                require(inside==(sign<=0),"full status mismatch")
            pos+=int(sign>0)
            neg+=int(sign<0)
            counts["ties"]+=int(sign==0)
            smallest=sign if smallest is None else min(smallest,sign)
            for d in g["obligations"]:
                j=d["rival"]
                audit_direction(d,g["axes"],x,raw[m]-raw[j],logits[m]-logits[j],D)
                counts["checked_directions"]+=1
        require(pos==g["mass"] or not any(g["votes"].values()),"nonpositive member")
        pref="fixed" if g["fixed"] else "moving"
        counts[pref+"_groups"]+=1
        counts[pref+"_inputs"]+=g["mass"]
        counts[pref+"_all_strict"]+=int(pos==g["mass"])
        counts[pref+"_pure_mass"]+=g["mass"]*int(pos==g["mass"])
        counts[pref+"_genuinely_multi"]+=int(g["free_axes"]>=2)
        counts[pref+"_positive"]+=pos
        counts[pref+"_all_bad"]+=int(not pos)
        for d in g["obligations"]:
            counts[pref+"_directions"]+=1
            counts[pref+"_exact_product_improvement"]+=int(d["exact"]["gap"]>d["old"]["R"])
            counts[pref+"_R_improvement"]+=int(d["old"]["R"]*I>max(d["old"]["prefix_exact_units298"],
                                              d["old"]["endpoint"]*I))
            timings.update(d["seconds"])
        for method,b in g["votes"].items():
            if b:
                key=pref+"_"+method
                counts[key+"_passed"]+=1
                counts[key+"_credited"]+=g["mass"]
                counts[key+"_two_axes"]+=int(g["free_axes"]>=2)
        if g["fixed"]:
            flags=g["votes"]
            for name in ("aggregate0","aggregate16","aggregate31","aggregate31_half"):
                added=flags[name] and not flags["prior"]
                counts[name+"_extra_groups"]+=int(added)
                counts[name+"_extra_inputs"]+=int(added)*g["mass"]
                counts[name+"_extra_two_axes"]+=int(added and g["free_axes"]>=2)
            counts["phase_independent"]+=int(flags["aggregate31"] and not flags["without_phase"])
            counts["bins_independent"]+=int(flags["aggregate31"] and not flags["without_bins"])
            if pos==g["mass"]:
                examples.append(dict(number=number,size=g["mass"],axes=g["axes"],free=g["free_axes"],
                                     minimum=smallest,successes=[k for k,v in flags.items() if v]))
    require(len(seen)==record["statistics"].get("multiple",0),"census")
    return dict(counts=dict(counts),times=dict(timings),examples=examples)
