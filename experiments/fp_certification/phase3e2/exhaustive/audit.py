"""Audits independent of timed hardware scanning. No input to proof generation."""
from collections import Counter
from hashlib import sha256
from math import comb
from time import perf_counter

import numpy as np

from ...phase3c import arithmetic as fp
from ...phase3c.checker import require
from ..scale import certificate, bench
from . import engine as e
from .calibration import verify_front


def rank_tables(flags,orders,failed):
    """Count observed failures in every group, independently rebuilding all group sizes."""
    k = flags.shape[3]
    v = flags.shape[1]
    require(flags.shape==(2,v,v,k,v) and v==64 and k in (4,5),"flag shape")
    inverse = np.zeros_like(orders)
    for p in range(2):
        for q in range(v):
            for m in range(q,v):
                rank = orders[p,q,m,:m]
                require(sorted(rank.tolist())==list(range(m)),"rank permutation")
                inverse[p,q,m,rank] = np.arange(1,m+1,dtype=np.int16)
    expected = np.zeros((v,v,k,v),np.uint32)
    for m in range(v):
        for n in range(k):
            for rank in range(m+1):
                if n == 0 and rank:
                    continue
                size = comb(k-1,n)*(m**n if rank==0 else rank**n-(rank-1)**n)
                expected[:m+1 if n<k-1 else 0,m,n,rank] = size
                expected[m,m,n,rank] = size
    require(np.array_equal(expected>0,flags[0]>0) and np.array_equal(flags[0]>0,flags[1]>0),
            "group support")
    require(flags.max()<=4,"flag value")
    histogram = np.zeros_like(flags,dtype=np.uint32)
    for start in range(0,len(failed),65536):
        ids = failed[start:start+65536]
        digits = np.asarray([((ids >> (6*i)) & 63) for i in range(k)],np.int32)
        q, m = digits[0], digits.max(axis=0)
        n = (digits[1:] != m).sum(axis=0)
        for p in (0,1):
            r = inverse[p,q,m,digits[1:]].max(axis=0)
            require(np.all((r==0)==(n==0)),"rank and multiplicity")
            np.add.at(histogram[p],(q,m,n,r),1)
            # For n=0 the rank 0 slot already doubles as the coarse slot.
            update = n>0
            np.add.at(histogram[p,:,:, :,0],(q[update],m[update],n[update]),1)
    require(np.all(histogram<=expected),"more failures than members")
    details = {}
    coarse = np.zeros_like(expected,dtype=bool)
    coarse[:,:,:,0] = True
    fine = ~coarse
    fine[:,:,0,0] = True
    for name, p, where in (("coarse",0,coarse),("natural",0,fine),("mechanism",1,fine)):
        selected = where & (expected>0)
        mass = expected[selected]
        used = histogram[p][selected]
        code = flags[p][selected]
        require(int(mass.sum())==v**k and int(used.sum())==len(failed),"group census")
        methods = {}
        for rule, threshold in (("joint",3),("separate",4)):
            accepted = code>=threshold
            require(not np.any(accepted & (used>0)),"invalid positive")
            unresolved = ~accepted
            methods[rule] = dict(groups=len(used),certified=int(mass[accepted].sum()),
                proved_groups=int(accepted.sum()),unproved=int(mass[unresolved].sum()),
                unproved_strict=int((mass-used)[unresolved].sum()),failed=int(used.sum()),
                unproved_all_strict_groups=int(np.count_nonzero(unresolved & (used==0))),
                mixed_groups=int(np.count_nonzero((used>0)&(used<mass))),
                mixed_strict=int((mass-used)[used>0].sum()),
                all_failed_groups=int(np.count_nonzero(used==mass)),false_accept=0)
        methods["signal_failed"] = int(used[code>=2].sum())
        details[name] = methods
    require(np.array_equal(histogram[0,:,:,:,0],histogram[1,:,:,:,0]),"coarse counts")
    return details,histogram


def groups(w,source,packet,seal,failed):
    start = perf_counter()
    head,order,flags = certificate.unpack(packet,certificate.metadata(w,source))
    require(head==seal["header"] and sha256(packet).hexdigest()==seal["bytes"]["digest"],"seal changed")
    direct = bench.ids_audit(flags,order,failed)
    profiles,histogram = rank_tables(flags,order,failed)
    for p,policy in enumerate(("natural","mechanism")):
        totals=seal[policy]["counts"]
        for key in ("joint","separate"):
            require(profiles[policy][key]["certified"]==totals[key] and
                    profiles["coarse"][key]["certified"]==totals["coarse_"+key],"group mass disagreement")
    return dict(archived=direct,groups=profiles,group_audit_s=perf_counter()-start),histogram


def numerical(lib,w,ids,cases,reference=False):
    t = perf_counter()
    front = e.prepare(lib,w)
    k = front.k
    audit = dict(front=verify_front(w,front),id_probes=0,logits=0)
    if reference:
        full = e.prepare(lib,w,True)
        require(np.array_equal(front.arrays[3],full.arrays[3]),"exponent vs direct MPFR")
        audit.update(exp_checked=front.n_exp,mpfr_direct=full.fallback)
        del full
    timing = perf_counter()
    bad = np.zeros(64**(k-1),np.uint64)
    h = sha256()
    for x in cases:
        value = 0
        for token in x:
            value = (value<<6)+int(token)
        index = int(np.searchsorted(ids,value))
        negative = index < len(ids) and int(ids[index]) == value
        q, offset = x[-1], value>>6
        _, block = e.run_block(lib,front,bad,None,q,q+1,offset&-64,64,e.VARIANT,True)
        y = fp.forward(w,tuple(x))
        target = max(x)
        expected = y[target]<=max(t for i,t in enumerate(y) if i!=target)
        exact = e.as_float(y)
        require(np.array_equal(block[offset&63],exact),"full vector mismatch")
        require(negative==expected==bool(int(bad[offset])&(1<<q)),"scalar audit")
        h.update(exact)
        audit["id_probes"]+=1
        audit["logits"]+=len(y)
    audit.update(probe_digest=h.hexdigest(),front_audit_s=timing-t,probe_s=perf_counter()-timing)
    return audit


def probes(k,failed,samples):
    cases = [list(x) for x in samples]
    cases.extend([[0]*k,[63]*k,[63]+[0]*(k-1),[0]*(k-1)+[63]])
    for i in (0,len(failed)//2,len(failed)-1):
        if 0<=i<len(failed):
            uid = int(failed[i])
            cases.append([(uid>>(6*j))&63 for j in reversed(range(k))])
    return sorted(set(map(tuple,cases)))
