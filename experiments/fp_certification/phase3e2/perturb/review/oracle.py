"""Independent finite-value and all-mask oracles. Uses no perturb code."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from hashlib import sha256
import json
import os
import psutil

for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
self_process=psutil.Process()
if hasattr(self_process,"cpu_affinity"):
    cores=self_process.cpu_affinity()
    self_process.cpu_affinity([17 if 17 in cores else min(set(cores)-{2})])

from .... import preflight as ref

I=ref.ONE
MAX=((1<<24)-1)<<253
U=I>>23
HERE=Path(__file__).parent


def need(status,why="incorrect result"):
    if not status:
        raise ArithmeticError(why)


def hashes(files):
    return {f.relative_to(HERE.parents[2]).as_posix():sha256(f.read_bytes()).hexdigest() for f in files}


def receipt(file,data,write):
    obj=json.loads(json.dumps(data))
    dst=HERE/file
    if write:
        with dst.open("x",encoding="utf8",newline="\n") as f:
            json.dump(obj,f,indent=2,sort_keys=True)
    else:
        need(json.loads(dst.read_bytes())==obj,"receipt changed")
    print(file,sha256(dst.read_bytes()).hexdigest(),self_process.cpu_affinity(),flush=True)


def up(x):
    """Use integer spacing toward +infinity, including the smaller left binade."""
    need(-MAX<=x<MAX and ref.rn(x)==x,"nonrepresentable")
    return x+(1<<max(0,abs(x+1 if x<0 else x).bit_length()-24))


@lru_cache(maxsize=4096)
def neighbors(x,k):
    need(type(x) is int and type(k) is int and 0<=k<=8 and abs(x)<=MAX and ref.rn(x)==x,"invalid domain")
    a=b=x
    values={x}
    for _ in range(k):
        if a>-MAX:
            a=-up(-a)
            values.add(a)
        if b<MAX:
            b=up(b)
            values.add(b)
    return tuple(sorted(values))


def bounds(rows):
    return [(min(v),max(v)) for v in rows]


def brute(samples,A,B,h):
    """Three distinct failure concepts using every possible column assignment.

    samples is an explicit list of vectors including all corners of the box.
    Marginal min/max scores are therefore exact by monotonicity, even if a
    discrete sample omits some interior points. The same-y minima below are
    claims about the explicitly listed points only.
    """
    d=len(A)
    ones=(1<<len(samples))-1
    def enc(col):
        for weights in product(*(neighbors(w,h) for w in col)):
            mask=sum(1<<i for i,(x,y) in enumerate(zip(col,weights)) if x!=y)
            hits=[ref.dot(y,weights) for y in samples]
            yield mask,min(hits),max(hits),hits,weights
    aa=list(enc(A))
    bb=list(enc(B))
    low=high=universal=d+1
    costs=[d+1]*len(samples)
    worst=[0]*(d+1)
    checked=0
    for ma,la,ha,va,u in aa:
        for mb,lb,hb,vb,v in bb:
            charge=(ma|mb).bit_count()
            checked+=1
            if la<=hb and charge<low:
                low=charge
            if ha<=lb and charge<high:
                high=charge
            flags=0
            for pos,(a,b) in enumerate(zip(va,vb,strict=True)):
                if a<=b:
                    flags|=1<<pos
                    costs[pos]=min(costs[pos],charge)
            if flags==ones and charge<universal:
                universal=charge
            worst[charge]=max(worst[charge],flags.bit_count())
    for i in range(1,d+1):
        worst[i]=max(worst[i-1],worst[i])
    need(low<=min(costs)<=max(costs)<=universal<=high,"quantifier order")
    return dict(low=low,high=high,joint_bad=universal,points=costs,changed_row_assignments=checked,
                pointwise_failures=[sum(z<=r for z in costs) for r in range(d+1)],
                common_max_failures=worst)


def row_states(Y,A,B,h,toward_upper):
    """Compute local extrema by explicitly testing ALL nearby weight values."""
    out=[]
    for (l,r),a,b in zip(Y,A,B,strict=True):
        choices=[]
        for paid in (0,1):
            u=neighbors(a,paid*h)
            v=neighbors(b,paid*h)
            def ends(weight):
                return sorted((ref.rn(l*weight,I),ref.rn(r*weight,I)))
            # For the upper witness choose one pair of fixed weights for
            # the entire activation box. For the lower threshold give each
            # side its own end of the activation box.
            target=min((ends(x)[int(toward_upper)],x) for x in u)
            rival=max((ends(x)[int(not toward_upper)],x) for x in v)
            choices.append((target[0],rival[0],target[1],rival[1]))
        out.append(choices)
    return out


def add(pair,term):
    return ref.rn(pair[0]+term[0]),ref.rn(pair[1]+term[1])


def masks(states):
    """Exact minimum over every mask, no Pareto pruning."""
    d=len(states)
    result=d+1
    best_margin=[None]*(d+1)
    witness=None
    for selected in product((0,1),repeat=d):
        final=(0,0)
        for terms,k in zip(states,selected,strict=True):
            final=add(final,terms[k])
        charge=sum(selected)
        gap=final[0]-final[1]
        if best_margin[charge] is None or gap<best_margin[charge]:
            best_margin[charge]=gap
        if gap<=0 and charge<result:
            result=charge
            witness=selected
    return result,best_margin,witness


def merge(left,right):
    """Merge two image chains that are already monotone in both coordinates."""
    i=j=0
    front=[]
    while i<len(left) or j<len(right):
        if i==len(left) or (j<len(right) and left[i][0]>right[j][0]):
            val=right[j][0]
        else:
            val=left[i][0]
        representative=None
        while i<len(left) and left[i][0]==val:
            representative=left[i]
            i+=1
        while j<len(right) and right[j][0]==val:
            if representative is None or representative[1]<right[j][1]:
                representative=right[j]
            j+=1
        if not front or front[-1][1]<representative[1]:
            front.append(representative)
    return front


def pareto(states):
    """Linear merging; charges count permitted rows with unchanged options allowed."""
    curves=[[(0,0,0)]]
    peak=1
    first=[curves]
    for depth,terms in enumerate(states):
        def transform(pool,k):
            image=[(*add((x,y),terms[k]),mask|(k<<depth)) for x,y,mask in pool]
            need(all(a<=x and b<=y for (a,b,_),(x,y,z) in zip(image,image[1:])),"nonmonotone")
            return image
        children=[]
        for fee in range(depth+2):
            u=transform(curves[fee],0) if fee<=depth else []
            v=transform(curves[fee-1],1) if fee else []
            chain=merge(u,v)
            need(chain and all(a<x and b<y for (a,b,_),(x,y,z) in zip(chain,chain[1:])),
                 "not a Pareto chain")
            children.append(chain)
            peak=max(peak,len(chain))
        curves=children
        first.append(curves)
    gaps=[min(x-y for x,y,mask in chain) for chain in curves]
    index=next((k for k,z in enumerate(gaps) if z<=0),len(states)+1)
    witness=None if index==len(curves) else min(mask for x,y,mask in curves[index] if x<=y)
    return dict(budget=index,peak=peak,witness=witness,gaps=gaps,stages=first)


def verify_small(Y,A,B,h,stats=None):
    samples=list(product(*[sorted(set(row)) for row in Y]))
    data=brute(samples,A,B,h)
    for upper,key in ((False,"low"),(True,"high")):
        states=row_states(Y,A,B,h,upper)
        base,gaps,witness=masks(states)
        dp=pareto(states)
        need(data[key]==base==dp["budget"],"threshold mismatch")
        need(dp["gaps"]==gaps and all(x>=y for x,y in zip(gaps,gaps[1:])),"complete margin curve")
        if upper and dp["witness"] is not None:
            pair=[steps[(dp["witness"]>>i)&1] for i,steps in enumerate(states)]
            first=tuple(p[2] for p in pair)
            second=tuple(p[3] for p in pair)
            need(sum(int(a!=u or b!=v) for a,b,u,v in zip(A,B,first,second))==base,
                 "not minimum paid rows")
            need(max(ref.dot(x,first) for x in samples)<=min(ref.dot(x,second) for x in samples),
                 "uniform upper witness")
        if stats is not None:
            stats["peak"]=max(stats["peak"],dp["peak"])
            stats["masks"]+=1<<len(Y)
            stats["state_layers"]+=sum(len(c) for c in dp["stages"])
    if stats is not None:
        stats["cases"]+=1
        stats["column_pairs"]+=data["changed_row_assignments"]
        stats["corners"]+=len(samples)
        stats["pointwise_visits"]+=data["changed_row_assignments"]*len(samples)
        stats["exact_box"]+=int(data["low"]==data["high"])
        stats["strict_low"]+=int(data["low"]<min(data["points"]))
        stats["strict_high"]+=int(data["high"]>data["joint_bad"])
        stats["point_common_gap"]+=int(max(data["points"])<data["joint_bad"])
        stats["shared_matrix_gap"]+=int(data["pointwise_failures"]!=data["common_max_failures"])
    return data
