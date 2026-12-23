"""Independent ordered readout DP, all-point checks and precise counterexamples."""
from .runtime import receipt,digest,HERE
from . import exact
from .. import transfer,grid
from ...numerics import prefix,numeric,terminal
from ....phase3d2 import half
from .... import preflight as ref
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from random import Random
import json

R=Random(4708)
I=exact.I
STATIC=1<<600
need=exact.need


def pitch(pair):
    l,r=pair
    if l==r:
        return STATIC
    if l<=0<=r:
        return 1
    v=min(abs(l),abs(r))
    s=1
    while v>=s<<24:
        s*=2
    return s


def make_mul(y,weight):
    ends=sorted(p*weight for p in y)
    if ends[0]==ends[1]:
        stride=STATIC
    else:
        v=abs(weight)
        stride=pitch(y)
        while v%2==0:
            v//=2
            stride*=2
    return *ends,stride


def make_add(x,y):
    return x[0]+y[0],x[1]+y[1],min(pitch(x),pitch(y))


def arithmetic(source,m,j,redundant=False):
    paths=[(0,0),(0,0)]
    rounds=[]
    d=0
    for i,(xy,a,b) in enumerate(zip(source,m,j,strict=True)):
        left=make_mul(xy,a)
        right=make_mul(xy,b)
        bound=min(t*(a-b) for t in xy)
        z=exact.minimum(left,right,bound,I)[0]
        products=[tuple(ref.rn(p,I) for p in (lo,hi)) for lo,hi,s in (left,right)]
        p,q=[make_add(path,term) for path,term in zip(paths,products,strict=True)]
        before=d+z
        d=exact.minimum(p,q,before)[0] if i or redundant else z
        records=(z,before,d,p,q)
        rounds.append(records)
        paths=[(ref.rn(lo),ref.rn(hi)) for lo,hi,s in (p,q)]
    return d,rounds


def projected(source,m,j):
    left=prefix.column(source,m)
    right=prefix.column(source,j)
    old=prefix.compare(source,m,j,left,right)
    endpoint=prefix.endpoint_gap(left,right)
    return old,endpoint


def observe(choices,m,j,stats,*,omit=True):
    box=[(min(row),max(row)) for row in choices]
    value,trace=arithmetic(box,m,j)
    data=transfer.bound(box,m,j,trace=True)
    old,endpoint=projected(box,m,j)
    best=max(old[t] for t in ("box","prefix","lattice"))
    need(value==data["gap"],"different DP")
    need(value*I>=max(endpoint,best),"prior dominance")
    for oldrow,newrow,(plain,lattice) in zip(trace,data["trace"],old["trace"],strict=True):
        p,pre,g,a,b=oldrow
        need(newrow[:3]==(p,pre,g),"transition disagreement")
        need((newrow[4].lo,newrow[4].hi,newrow[4].step)==a and
             (newrow[5].lo,newrow[5].hi,newrow[5].step)==b,"progression disagreement")
        need(g*I>=lattice>=plain,"weaker transition than the ordered prefix")
    off={}
    if omit:
        for label in ("product","addition","lattice","common","final"):
            alt=transfer.bound(box,m,j,**{label:False})["gap"]
            need(alt<=value,"ablation dominance")
            if label=="common":
                need(alt*I==endpoint,"independent endpoints")
            stats[label+"_strict"]+=int(alt<value)
            off[label]=alt
    alternative=grid.strict(data["pre"],data["left"],data["right"])
    need(alternative["proves"]==(value>0),"signed exclusion")
    stats["checked_cells"]+=1
    stats["coordinates"]+=len(box)
    stats["strict_vs_prefix"]+=int(value*I>best)
    stats["strict_vs_both"]+=int(value*I>max(endpoint,best))
    stats["new_positive_over_both"]+=int(value>0>=max(endpoint,best))
    stats["positive"]+=int(value>0)
    minimum=None
    for x in product(*choices):
        p=q=0
        for a,b,y,st in zip(m,j,x,trace,strict=True):
            j1=ref.rn(a*y,I)
            j2=ref.rn(b*y,I)
            need(j1-j2>=st[0] and p+j1-q-j2>=st[1],"real precondition")
            p=ref.rn(p+j1)
            q=ref.rn(q+j2)
            need(p-q>=st[2],"real endpoint overclaim")
        stats["vector_visits"]+=1
        minimum=p-q if minimum is None else min(minimum,p-q)
    stats["tight_on_sample"]+=int(minimum==value)
    return value,minimum,best,endpoint,off


def next_number(p):
    return p+exact.step(p if p>=0 else p+1)


def narrow(exponent):
    if exponent==-1:
        a=R.randint(-8,4)
    elif exponent==-2:
        a=R.choice((-1,1))*(1<<R.randrange(23,241))
        a-=R.randrange(3)*exact.step(a)
    else:
        a=R.choice((-1,1))*(R.randrange(1<<23,1<<24)<<exponent)
    row=[a]
    for i in range(R.randrange(4)):
        row.append(next_number(row[-1]))
    return row


def weight():
    k=R.randrange(6)
    if k==0:
        return 0
    if k<=2:
        return R.choice((1,-1))*(I>>R.randrange(0,149))
    if k==3:
        return R.randint(-16,16)*(I>>4)
    return R.choice((-1,1))*R.randrange(1<<23,1<<24)<<R.randrange(119,131)


def tables():
    tight=Counter()
    sparse=Counter()
    for n in (2,3,4,5):
        for i in range(120):
            def x():
                if i%4==0:return narrow(-1)
                if i%4==1:return narrow(-2)
                if i%4==2:return narrow(R.randrange(119,130))
                return narrow(R.randrange(0,200))
            rows=[x() for _ in range(n)]
            m=[weight() for row in rows]
            t=[weight() if i%3==0 or j+1==n else m[j] for j in range(n)]
            observe(rows,m,t,tight)
    for n in (2,4,8,32):
        for i in range(12):
            rows=[]
            for j in range(n):
                value=R.choice((-1,1))*R.randrange(1,25)*(1<<R.choice((85,118,146,152)))
                rows.append([value,-value] if j<2 else [value])
            m=[R.randint(-16,16)*(I>>4) for row in rows]
            t=[m[j] if i%2 and j+1<n else R.randint(-16,16)*(I>>4) for j in range(n)]
            observe(rows,m,t,sparse,omit=False)
    return dict(complete_boxes=dict(tight),wide_sample_only=dict(sparse))


def old_failure():
    trace=json.loads((HERE.parent/"diagnosis_v0.json").read_bytes())
    args=trace["endpoints"],trace["m"],trace["j"]
    previous,a=arithmetic(*args,redundant=True)
    repaired,b=arithmetic(*args)
    need(previous==trace["g"] and previous*I<trace["reference"]<=repaired*I,"first-round defect")
    need(repaired<=trace["true_minimum"],"repair")
    return dict(initial_gap=previous,corrected_gap=repaired,
        old_prefix_units_squared=trace["reference"],actual_minimum=trace["true_minimum"],
        first_raw=a[0][1],redundant=a[0][2],kept=b[0][2])


def weights(name):
    U=I>>23
    shared=[[I,0],[0,0]]
    if name=="transfer_advantage":
        E=[[5*I//2,0],[7*I//2,0],[0,I]]
        O=shared
        out=[[I,I,I],[0,0,3*U//4]]
    elif name=="shared_projection_advantage":
        E=[[I,0],[3*I,0],[0,I]]
        O=[[I,I],[0,0]]
        out=[[0,0,-I],[0,0,I]]
    elif name=="abstract_gap":
        E=[[2*I,0],[2*I+2*U,0],[0,I]]
        O=shared
        out=[[I+U,I+U,I+2*U],[0,0,0]]
    else:
        raise ValueError(name)
    return dict(E=E,V=shared,P=[[0,0],[0,0]],Q=[[0,0],[0,0]],K=[[0,0],[0,0]],O=O,U=out)


def toy(name):
    w=weights(name)
    axes=[[0,1],[2]]
    h=half.Bound(w)
    source=h.envelope(axes)["y"]
    m=h.U[2]
    j=h.U[0]
    U=I>>23
    H=[item["weighted"] for item in h.prove(axes)]
    N=[item["weighted"] for item in numeric.Numeric(w,bound=h).prove(axes)]
    endpoint=terminal.decide(w,(h.r,h.s,h.v),axes,[0,1])
    old,basic=projected(source,m,j)
    run=transfer.bound(source,m,j)
    full=run["gap"]
    need(full==arithmetic(source,m,j)[0],"toy reference transfer")
    true=[]
    for x in product(*axes):
        y=ref.forward(w,x)
        need(y[0]==y[1],"rival identity")
        true.append(y[2]-y[0])
    alternatives={key:transfer.bound(source,m,j,**{key:False})["gap"]
                  for key in ("addition","product","lattice","common","final")}
    tie=grid.maximum_tie(run["left"],run["right"])
    if name=="transfer_advantage":
        need(max(*H,*N)<0 and endpoint is None and full==U and true==[U,U],"separation")
        need(alternatives["product"]==alternatives["lattice"]==0 and
             alternatives["final"]==-U//4 and tie[0]==-U//4,"phase")
    elif name=="shared_projection_advantage":
        need(min(*H,*N)>0 and full==0 and true==[I,I],"reverse separation")
    else:
        need(full==0 and true==[U,U],"incompleteness")
        A=(I+2*U+U//2)*I
        B=(I+2*U-U//2)*I
        a=make_mul(source[0],m[0])
        b=make_mul(source[0],j[0])
        need(exact._window(a,A,A) and exact._window(b,B,B) and
             A-B==I*U and ref.rn(A,I)==ref.rn(B,I),"wrong abstract witness")
    return dict(weights=w,source=source,H40=H,N40=N,terminal=endpoint,rawI=run["pre"],
         gapI=full,truthI=true,unit=I,old_prefix=old["prefix"],old_endpoint=basic,
         omitI=alternatives,tieI=tie[0])


def main():
    cli=ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    files=[Path(__file__),*(Path(f.__file__) for f in (terminal,prefix,numeric,grid,transfer,half,exact,ref)),
           HERE/"runtime.py",HERE.parent/"diagnosis_v0.json"]
    src=digest(files)
    examples={k:toy(k) for k in ("transfer_advantage","shared_projection_advantage","abstract_gap")}
    failure=old_failure()
    print(failure,flush=True)
    results=tables()
    print(results,flush=True)
    need(src==digest(files),"code drift")
    receipt("propagation.json",dict(sources=src,examples=examples,previous_failure=failure,tests=results),args.write)


if __name__=="__main__":
    main()
