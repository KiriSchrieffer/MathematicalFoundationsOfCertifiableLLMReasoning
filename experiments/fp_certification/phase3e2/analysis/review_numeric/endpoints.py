"""Independent direct readout and exact midpoint audit on sealed local obligations."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import gzip
import json
from math import prod
import struct

from .common import I,HERE,Record,mem,need,sha,output,read,unpack,cid
from .... import preflight as ref
from ...numerics import terminal,numeric,verify,controls
from ...diagnostics.prefix import pair_bound

Q=1<<40


def trace(w,x):
    rows=[ref.add(w["E"][t],pos) for t,pos in zip(x,w["P"],strict=True)]
    q=ref.linear(rows[-1],w["Q"])
    keys=[ref.linear(z,w["K"]) for z in rows]
    scores=[ref.rn(ref.dot(q,key)*I,ref.sqrt_int(len(q))) for key in keys]
    h=[ref.exp_negative(ref.rn(s-max(scores))) for s in scores]
    D=ref.total(h)
    vals=[ref.linear(z,w["V"]) for z in rows]
    p=[ref.rn(z*I,D) for z in h]
    z=ref.linear(p,vals)
    y=ref.add(rows[-1],ref.linear(z,w["O"]))
    return D,z,y


def half_radius(x):
    # radius as a fraction in Phase 3C integer grid units.
    if x==0:
        return F(0)
    power=max(0,(abs(x).numerator//abs(x).denominator).bit_length()-24)
    return F(1<<power,2)


def last(y,col):
    acc=ref.dot(y[:-1],col[:-1])
    product=F(y[-1]*col[-1],I)
    rounded=ref.rn(product.numerator,product.denominator)
    raw=acc+rounded
    final=ref.rn(raw)
    need(final==ref.dot(y,col),"last addition inconsistent")
    prod_radius=half_radius(product)
    radius=half_radius(F(raw))
    old_radius=half_radius(abs(acc+product)+prod_radius)
    need(abs(product-rounded)<=prod_radius and abs(raw-final)<=radius,"radius")
    return dict(prefix=F(acc),exact_product=product,product=F(rounded),pre_add=F(raw),logit=F(final),
                product_half=prod_radius,add_half=radius,old_add_half=old_radius,
                product_residual=rounded-product,add_residual=F(final-raw))


def old_reverse(target,other):
    def center(t):
        return t["prefix"]+t["exact_product"]
    def losses(t):
        return t["product_half"]+t["old_add_half"]
    return center(other)-center(target)-losses(target)-losses(other)


def rounded_units(t):
    return {k:str(v/I) for k,v in t.items()}


def sparse(r,x,name="gate"):
    """Parse only the final interval label of the K=4 payload containing x."""
    raw=gzip.decompress(r.raw("sparse/"+name+".gz"))
    size=struct.unpack_from("<I",raw)[0]
    meta=json.loads(raw[4:4+size])
    need(meta["archive"]==r.archive and meta["weights"]==r.identity and
         (meta["k"],meta["v"],meta["d"])==(4,64,32),"fast model")
    where=4+size
    out=[]
    for q in range(64):
        n,labels=struct.unpack_from("<II",raw,where)
        where+=8
        end=where+32*n
        used=0
        for pos in range(n):
            key,X,Y,R=struct.unpack_from("<QQQQ",raw,where+32*pos)
            if not R:
                continue
            label=struct.unpack_from("<h",raw,end+2*used)[0]
            used+=1
            if q!=x[-1]:
                continue
            group,extra=divmod(key&0xffffffff,4096)
            target,locked=divmod(group,5)
            free=[i for i in range(3) if i!=locked][-2:]
            fixed=next(i for i in range(3) if i not in free)
            rows=[None,None,None,[q]]
            rows[free[0]],rows[free[1]],rows[fixed]=unpack(X),unpack(Y),[extra//64]
            if all(t in opts for t,opts in zip(x,rows,strict=True)):
                need(target==max(x),"fast target")
                out.append(dict(index=pos,query=q,axes=rows,label=label,rivals=unpack(R)))
        need(used==labels,"fast label count")
        where=end+2*labels
    need(where==len(raw) and len(out)==1,"missing or repeated terminal")
    return out[0]


def diagnose(item,model,r):
    w=r.weights()
    ax=item["axes"]
    need(item["kind"]=="?" and item["size"]==1,"not an old uncertain singleton")
    x=[row[0] for row in ax]
    m=max(x)
    matches=[t for t in model["cases"] if t["axes"]==ax]
    need(len(matches)==1,"unresolved noncanonical group")
    exact=matches[0]
    j=exact["rival"]
    position=[sparse(r,x,k) for k in ("gate","pair","column")]
    need(all(p["rivals"]==[j] and p["axes"]==ax for p in position),"different terminal obligation")
    D,z,y=trace(w,x)
    raw=controls.Controls(w)
    base=raw.base
    old=base.envelope(ax)
    need(old["dmin"]==D==old["dmax"] and all(l==h==v for (l,h),v in
             zip(old["y"],y,strict=True)),"nondegenerate hidden state")
    v=verify.Checker(w)
    run=numeric.Numeric(w,bound=base)
    claim=run.prove(ax,[j])
    need(v.verify(ax,[j],claim),"invalid original numerical claim")
    t=raw.evaluate(ax,[j])[0]
    need(t["scores"]==exact["scores"] and t["scores"]["N"]==claim[0]["weighted"]<=0 and
         t["scores"]["H"]<=0,"frontier discrepancy")
    target=last(y,[a[m] for a in w["U"]])
    other=last(y,[a[j] for a in w["U"]])
    old_rev=old_reverse(target,other)
    check_rev=F(pair_bound(old["y"],base.U[j],base.U[m],31),I)
    need(check_rev==old_rev and check_rev<=0,"preexisting reverse certificate")
    gap=target["logit"]-other["logit"]
    need(gap!=0,"unexpected tie")
    label=0 if gap>0 else -1-j
    need(all(p["label"]==label for p in position) and ((cid(x) in r.failures())==(gap<0)),
         "counterpart mismatch")
    need(terminal.decide(w,(base.r,base.s,base.v),ax,[j])==label,"terminal status mismatch")
    # Isolate the final operation: signed difference of the two exact sums,
    # plus only the two unsigned *last* half-spacings.
    pre=target["pre_add"]-other["pre_add"]
    H=target["add_half"]+other["add_half"]
    centered=pre-H
    need((centered*D*Q)//(I**2)==claim[0]["weighted"],"old P did not end at this bound")
    mids=(target["logit"]+other["logit"])/2
    spacing=abs(gap)
    ordered=sorted([target["logit"],other["logit"]])
    step=1<<max(0,abs(int(ordered[0])).bit_length()-24)
    need(step==spacing and min(ordered)>0,"expected adjacent positive logits")
    need(min(target["pre_add"],other["pre_add"])<=mids<=max(target["pre_add"],other["pre_add"]),
         "cell boundary")
    frac=lambda u:str(u/spacing)
    return dict(seed=r.seed,root=item["root"],trigger=exact["index"],x=x,id=cid(x),target=m,rival=j,
        old_verdict="?",new_local_code=label,sparse=position,
        old_H=t["scores"]["H"],old_S=t["scores"]["S"],old_P=t["scores"]["P"],
        old_N=claim[0]["weighted"],cut=claim[0]["prefix_cut"],grid_cut=claim[0]["lattice_cut"],
        denominator=str(F(D,I)),target_side=rounded_units(target),rival_side=rounded_units(other),
        winner="target" if gap>0 else "rival",gap=str(gap/I),ulp=str(spacing/I),half_sum=str(H/I),
        raw_gap=str(pre/I),raw_gap_ulp=frac(pre),midpoint=str(mids/I),
        target_offset_ulp=frac(target["pre_add"]-mids),rival_offset_ulp=frac(other["pre_add"]-mids),
        final_gap_in_ulps=frac(gap),old_reverse=str(old_rev/I),reverse_in_ulps=frac(old_rev),
        forward_unsigned_in_ulps=frac(pre-H),reverse_unsigned_in_ulps=frac(-pre-H),
        final_error_effect_ulp=frac(target["add_residual"]-other["add_residual"]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    path=HERE/"panel.json"
    data=json.loads(path.read_bytes())
    cases=[]
    for model in data["models"]:
        for entry in model["frontier"]["cases"]:
            if entry["kind"]=="?":
                cases.append(diagnose(entry,model,Record(model["panel"])))
    need({c["seed"] for c in cases}=={61035,61045,61089} and len(cases)==3,"not the three closed exceptions")
    sources=[Path(__file__),HERE/"common.py",path,Path(ref.__file__),Path(terminal.__file__)]
    result=dict(scope="Sealed K4 local endpoint obligations only. No retrospective coverage changes.",
                reviewed={p.name:sha(p.read_bytes()) for p in sources},cases=cases)
    output("endpoints.json",result,args.write)
    print([[c[k] for k in ("seed","target","rival","gap","raw_gap_ulp","target_offset_ulp",
                          "rival_offset_ulp","forward_unsigned_in_ulps","reverse_in_ulps","new_local_code")]
           for c in cases])


if __name__=="__main__":
    main()
