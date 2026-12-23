"""Post-decision Phase 3E membership, paired, budget and radius audits.

No development receipts and no truth-driven decisions. All ID arrays here are
in C order. Only the residual domain needs per-input ownership: the complement
was accepted by the common F4 stage and is checked against the full failure set.
"""
from hashlib import sha256
from itertools import product, combinations
from math import prod
from unittest.mock import patch
from time import perf_counter

import numpy as np

from ..phase3c.checker import require
from ..phase3d2 import ablation, half
from ..phase3d2.cells import THRESHOLD, GATE, DEPTH
from ..phase3d2.exact_audit import Model, check_claim
from ..phase3d2.experiment import wire


DOMAIN = 64**4
CAPS = (4096, 16384, 32768)
METHODS = ("base", "half", "uniform", "coupled", "ranged", "mixed")


def _ids(values):
    x = np.asarray(values)
    require(x.ndim == 1 and (not len(x) or (x.dtype.kind in "iu" and
            x[0] >= 0 and x[-1] < DOMAIN and np.all(x[1:] > x[:-1]))), "bad census IDs")
    return x.astype(np.uint32, copy=False)


def _id(a,b,c,q):
    return ((a*64+b)*64+c)*64+q


def _coordinates(g,lo,hi):
    q,m,n,S,out,cut,pattern = g
    require(0<=q<=m<64 and 0<=n<=3-(q<m) and S==sorted(set(S)) and
            all(0<=t<m for t in S), "bad residual group")
    if pattern == -1:
        # The Cubic proposal can itself fail. Enumerate its entire low set
        # independently of the fast fallback that generated the first cells.
        require(not out and cut==-1 and not lo and not hi, "bad interior fallback")
        for slots in combinations(range(3), n):
            for tokens in product(S,repeat=n):
                row=[m]*3
                for i,t in zip(slots,tokens,strict=True):
                    row[i]=t
                yield _id(*row,q)
    else:
        require(len(lo)==len(hi)==3 and all(0<=a<=b<64 for a,b in zip(lo,hi,strict=True))
                and 0<=pattern<8 and pattern.bit_count()==n and out==int(n>0)
                and (0<=cut<m if n else cut==-1), "bad outside window")
        for row in product(*(range(a,b+1) for a,b in zip(lo,hi,strict=True))):
            if max(*row,q)!=m or sum((x<m)<<i for i,x in enumerate(row))!=pattern:
                continue
            low=[x for x in row if x<m]
            if max(low,default=-1)==cut and bool(out)==any(t not in S for t in low):
                yield _id(*row,q)


def _domain(roots, failure, low):
    require(not len(np.intersect1d(failure,low,assume_unique=True)),"low and failure overlap")
    by_id={}
    labels=[]
    for i,(g,lo,hi,count,depth,score) in enumerate(roots):
        require(count>0 and score<=0, "nonresidual root")
        start=len(by_id)
        for x in _coordinates(g,lo,hi):
            require(x not in by_id, "overlapping residual groups")
            by_id[x]=len(by_id)
            labels.append(i)
        require(len(by_id)-start==count, "residual census")
    ids=np.fromiter(by_id,dtype=np.uint32,count=len(by_id))
    fail=np.isin(ids,failure,assume_unique=True)
    near=np.isin(ids,low,assume_unique=True)
    require(int(fail.sum())==len(failure),"common certificate includes a failed or tied input")
    return by_id,labels,ids,fail,near


def _valid_axes(axes):
    return len(axes)==4 and len(axes[-1])==1 and all(axis and
        all(type(t) is int and 0<=t<64 for t in axis)
        and all(a<b for a,b in zip(axis,axis[1:])) for axis in axes)


def _children(parent, first, second):
    require(parent[0]==first[0]==second[0] and parent[5]==first[5]+second[5],
            "wrong sibling count or root")
    split=0
    for init,a,b in zip(parent[2],first[2],second[2],strict=True):
        if init==a==b:
            continue
        require(not split and sorted([*a,*b])==list(init),"children not an exact disjoint split")
        split+=1
    require(split==1,"not binary siblings")


def _exact(model, row, evidence):
    flags,items,minimum,gap = check_claim(model,row,evidence)
    rivals=[x["rival"] for x in evidence]
    m,M,values=model.exact(row[2])
    require(len(values)==63 and all(type(j) is int and 0<=j<64 and j!=m for j in rivals),
            "rival direction set")
    with patch.object(half,"half",ablation.mixed):
        mixed=model.bound.prove(row[2],rivals)
    require(all(a["weighted"]<=b["weighted"] for a,b in zip(mixed,evidence,strict=True)),
            "half bound below mixed")
    flags["mixed"]=all(z["weighted"]>0 for z in mixed)
    sign=(minimum>0)-(minimum<0)
    return (flags, dict(old_sign=sign, old_floor80=(minimum<<80)//model.unit,
                        projection_gap44=gap, rivals=rivals, cases=len(items),
                        mixed=[r["weighted"] for r in mixed],
                        directions_sha256=sha256(wire([M,model.unit,values])).hexdigest()))


def _first_stats(sizes, active, near):
    size=sizes[active]
    vals,multiplicity=np.unique(size,return_counts=True)
    hist={str(int(k)):int(v) for k,v in zip(vals,multiplicity,strict=True)}
    singles=hist.get("1",0)
    return dict(single=singles,multi=len(size)-singles,by_size=hist,
                single_low=int(np.count_nonzero((size==1)&near[active])))


def _profile(state, low, prior, prior_low, strict, nlow):
    base,hit = state[:2]
    ok=hit>0
    added=base>0
    gain=ok&~added
    ng=int(gain.sum())
    b=prior+int(added.sum())
    h=prior+int(ok.sum())
    bl=prior_low+int((added&low).sum())
    hl=prior_low+int((ok&low).sum())
    require(0<=b<=h<=strict and 0<=bl<=hl<=nlow and b+ng==h,"invalid coverage")
    result=dict(base_total=b,half_total=h,base_low=bl,half_low=hl,
                base_added=b-prior,half_added=h-prior,base_missed=strict-b,half_missed=strict-h,
                gain=ng,gain_low=hl-bl,gain_pp=100*ng/DOMAIN,
                gain_low_pp=100*(hl-bl)/nlow if nlow else None,
                missed_reduction=ng/(strict-b) if strict>b else None,
                missed_reduction_low=(hl-bl)/(nlow-bl) if nlow>bl else None)
    for key, sizes, mask in (("base",base,added),("half",hit,ok),("gain",hit,gain)):
        for suffix,value in _first_stats(sizes,mask,low).items():
            result[key+"_"+suffix]=value
    for name, sizes in zip(METHODS[2:],state[2:],strict=True):
        accepted=sizes>0
        require(not (accepted&~ok).any() and not (added&~accepted).any(),"ablation not nested")
        result[name+"_total"]=prior+int(accepted.sum())
        result[name+"_low"]=prior_low+int((accepted&low).sum())
        result[name+"_gain"]=result[name+"_total"]-b
        result[name+"_gain_multi"]=int(((sizes>1)&~added).sum())
        result[name+"_gain_single"]=int(((sizes==1)&~added).sum())
        result[name+"_single"]=int((sizes==1).sum())
    diff=ok&(state[-1]==0)
    result.update(half_over_mixed=int(diff.sum()),half_over_mixed_low=int((diff&low).sum()),
                  half_over_mixed_multi=int((diff&(hit>1)).sum()),
                  half_over_mixed_single=int((diff&(hit==1)).sum()))
    return result


def _pair(a,b,low,nlow):
    # a=signal, b=middle; each entry is its own first certifying group size.
    i,j=a>0,b>0
    u,v=i&~j,j&~i
    plus,minus=int(u.sum()),int(v.sum())
    left,right=int((u&low).sum()),int((v&low).sum())
    result=dict(gained=plus,lost=minus,net=plus-minus,
                gained_low=left,lost_low=right,net_low=left-right,
                net_pp=100*(plus-minus)/DOMAIN,
                net_low_pp=100*(left-right)/nlow if nlow else None)
    for name,sizes,mask in (("gained",a,u),("lost",b,v)):
        for suffix,value in _first_stats(sizes,mask,low).items():
            result[name+"_"+suffix]=value
    return result

def _replay(policy, data, model, cache, population, prior, prior_low, strict, nlow):
    by_id,labels,ids,fail,near=population
    rows=data["records"]
    proofs=dict(data["proofs"])
    require(len(proofs)==len(data["proofs"]) and all(type(i) is int and
            0<=i<len(rows) for i in proofs),"duplicate or invalid proof index")
    counts=[0]*(DEPTH+1)
    for row in rows:
        require(len(row)==8 and type(row[1]) is int and 0<=row[1]<=DEPTH,"malformed depth")
        counts[row[1]]+=1
    ends=np.cumsum(counts).tolist()
    caps={str(cap):min(ends[0]+cap,len(rows)) for cap in CAPS}
    stops=set(ends+list(caps.values()))
    require(all((stop-ends[0])%2==0 for stop in caps.values()),"partial sibling budget")
    # owner entries are first certifying group sizes, with zero for unknown.
    state=np.zeros((len(METHODS),len(ids)),dtype=np.int32)
    seen=bytearray(len(ids))
    profiles={}
    snapshots={}
    details=[]
    parents=[]
    pointer=0
    low_projection=set()
    layer_stats=[]

    def save(stop):
        profiles[stop]=_profile(state,near,prior,prior_low,strict,nlow)
        snapshots[stop]=state[:2].copy()

    if 0 in stops:
        save(0)
    for depth,count in enumerate(counts):
        require(depth==0 or count==2*len(parents),"incomplete sibling layer")
        nxt=[]
        mass=calls=directions=0
        for offset in range(count):
            index=pointer+offset
            row=rows[index]
            root,d,axes,b,h,n,tick,gate=row
            require(d==depth and all(type(x) is int for x in (root,b,h,n,tick,gate))
                    and 0<=b<=h<=1 and 0<=root and n>0 and _valid_axes(axes)
                    and prod(map(len,axes))==n and b==int(tick>=THRESHOLD)
                    and tick<=gate, f"invalid {policy} row {index}")
            if depth==0:
                q=axes[3][0]
                score=model.kernel.scores[q]
                peaks=[[s[t] for t in choice] for s,choice in zip(score,axes,strict=True)]
                M=max(map(max,peaks))
                pivot=next(i for i,p in enumerate(peaks) if max(p)==M)
                require(min(peaks[pivot])==M,"variable first score maximum")
                for coords in product(*axes):
                    i=by_id[_id(*coords)]
                    require(not seen[i] and labels[i]==root, "bad root membership")
                    seen[i]=1
            elif offset%2==0:
                _children(parents[offset//2],row,rows[index+1])
            if not b and n>1 and depth<DEPTH:
                nxt.append(row)
            mass+=n
            triggered=(not b and gate>=GATE)
            require((index in proofs)==triggered, "gate and proof mismatch")
            if triggered:
                evidence=proofs[index]
                require(evidence,"missing half evidence")
                key=wire([axes,tick,evidence])
                if key not in cache:
                    cache[key]=_exact(model,row,evidence)
                flags,info=cache[key]
                require(flags["weighted"]==bool(h),"incorrect half claim")
                require(all(not ok or h for ok in flags.values()),"non-nested ablation")
                details.append(dict(index=index,depth=depth,passes=flags,**info))
                calls+=1
                directions+=len(info["rivals"])
                # Only report projection effects for valid-but-weaker old bounds.
                if info["old_sign"]>0 and h:
                    low_projection.update(by_id[_id(*x)] for x in product(*axes))
            else:
                require(h==b,"ungated H admission")
                # The old unprojected sign is forced outside [-2112,0] by the
                # directed edge error bound. All closer calls were checked above.
                require(tick < -2112 or tick>0, "ambiguous unchecked old sign")
            if h:
                members=tuple(range(6)) if b else (1,)+tuple(
                    i for i,key in enumerate(METHODS[2:],2) if flags[key])
                # Failure membership is checked for *every* accepted cell, even
                # when an ancestor provided the first certificate.
                for x in product(*axes):
                    i=by_id[_id(*x)]
                    if fail[i]:
                        raise ArithmeticError(f"F0 non-strict acceptance: {policy} row {index}, {x}")
                    for method in members:
                        if not state[method,i]:
                            state[method,i]=n
            if index+1 in stops:
                save(index+1)
        layer_stats.append(dict(depth=depth,groups=count,inspected=mass,half_calls=calls,
                                half_rivals=directions))
        parents=nxt
        pointer+=count
    require(all(seen) and pointer==len(rows),"depth zero does not exhaust residual")
    require(not np.any(state[:,fail]),"non-strict acceptance")
    net_projection=sum(1 for i in low_projection if state[0,i]==0 and state[1,i]>0)
    summary=dict(levels=[dict(profiles[end],**stats) for end,stats in zip(ends,layer_stats,strict=True)],
                 budgets={key:dict(profiles[end],windows=end-ends[0],initial_groups=ends[0])
                          for key,end in caps.items()})
    diagnostic=dict(calls=len(details),rivals=sum(len(r["rivals"]) for r in details),
                    exact_negative=sum(x["old_sign"]<0 for x in details),
                    exact_zero=sum(x["old_sign"]==0 for x in details),
                    exact_positive=sum(x["old_sign"]>0 for x in details),
                    exact_rival_visits=63*sum(x["cases"] for x in details),
                    projection_only=net_projection,details=details)
    return summary,diagnostic,[snapshots[x] for x in ends],{c:snapshots[x] for c,x in caps.items()}


def assess(w, roots, decisions, failure_ids, low_ids):
    """Post-F0 audit. Never read another model's weights, tree, labels or status."""
    start=perf_counter()
    failure,low=_ids(failure_ids),_ids(low_ids)
    population=_domain(roots,failure,low)
    _,_,ids,fail,near=population
    prior=DOMAIN-len(ids)
    strict=DOMAIN-len(failure)
    prior_low=len(low)-int(near.sum())
    require(0<=prior_low<=prior<=strict and set(decisions)=={"middle","signal"},"bad cohorts")
    model=Model(w)
    cache={}
    policies,diagnostics,levels,budgets={},{},{},{}
    try:
        for policy in ("middle","signal"):
            policies[policy],diagnostics[policy],levels[policy],budgets[policy]=_replay(
                policy,decisions[policy],model,cache,population,prior,prior_low,strict,len(low))
        require(np.array_equal(levels["signal"][0],levels["middle"][0]),"initial decisions differ")
        def compare(a,b):
            obj=_pair(a[1],b[1],near,len(low))
            obj["base"]=_pair(a[0],b[0],near,len(low))
            return obj
        pairs=dict(levels=[compare(a,b) for a,b in zip(levels["signal"],levels["middle"],strict=True)],
                   budgets={str(cap):compare(budgets["signal"][str(cap)],budgets["middle"][str(cap)])
                            for cap in CAPS})
        totals={key:sum(r[key] for r in diagnostics.values()) for key in
                ("calls","rivals","exact_positive","exact_zero","exact_negative","exact_rival_visits")}
        totals.update(dual_forward_inputs=model.forward.cache_info().currsize,distinct_checks=len(cache),
                      policies=diagnostics)
        return dict(domain=DOMAIN,strict=strict,failed=len(failure),low=len(low),prior=prior,
                    prior_low=prior_low,residual=len(ids),roots=len(roots), false_accepted=0,
                    policies=policies,pairs=pairs,exact=totals,weight_sha256=model.sha,
                    seconds=perf_counter()-start)
    finally:
        model.forward.cache_clear()
        model.edge.cache_clear()
        model.kernel.beta.cache_clear()
        model.kernel.alpha.cache_clear()
        model.kernel.direction.cache_clear()
