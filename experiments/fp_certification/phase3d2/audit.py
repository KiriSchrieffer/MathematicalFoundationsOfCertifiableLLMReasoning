"""Post hoc Phase 3D.2 set audit. Never call from the search or certification path.

Reconstruct the 3D residual from archived windows and literal token predicates.
Use C-order IDs to verify all geometry, both paired decisions and inherited
coverage. No numerical or label information is returned to a proof engine.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import prod

import numpy as np

from experiments.fp_certification.phase3d2 import forest

DOMAIN = 64**4
UPPER = ("0", "1e-5", "1e-4", "1e-3", "1e-2", "0.1", "1", "+infinity")
MARGIN_SHA = {
    123: "bc06160df61f286242fd60a0971b5c751eca00a00778cc6ae4dc1da6fbcda8d5",
    17194: "f579400b6130a49e96a76bcd5a46a6cfadf2bde704d4233fae9de9ff4667bfc9",
    1951: "b165aab2d18af1198e79a4c80b8f0ebc5e01b829492fa0e72bb8aecf617b185f",
}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path, expected):
    data = path.read_bytes()
    _check(sha256(data).hexdigest() == expected, f"digest mismatch: {path}")
    return data


def _id(a, b, c, q):
    return ((a*64+b)*64+c)*64+q


def _members(g, lo, hi):
    """Independent integer census. Do not reuse forest.boxes to test the boxes."""
    q, m, n, S, outside, cut, pattern = g
    for x in product(*(range(a, b+1) for a,b in zip(lo,hi,strict=True))):
        low = [t for t in x if t < m]
        if max(*x,q) != m or len(low) != n:
            continue
        if sum((t<m)<<i for i,t in enumerate(x)) != pattern:
            continue
        if max(low,default=-1) == cut and any(t not in S for t in low) == outside:
            yield _id(*x,q)


def _hist(xs):
    bins = [0]*8
    for j in xs:
        bins[j] += 1
    return bins


@lru_cache(maxsize=3)
def _archive(seed):
    source = forest.RESULTS
    meta = json.loads(_read(source/f"margins-{seed}.json", MARGIN_SHA[seed]))
    _check(meta["seed"] == seed and tuple(meta["upper_inclusive"]) == UPPER, "margin labels")
    with np.load(BytesIO(_read(source/f"margins-{seed}.npz",meta["bins_sha256"])),
                 allow_pickle=False) as tab:
        ids, bins = tab["ids"], tab["bins"]
    _check(ids.ndim == 1 and ids.dtype == np.uint32 and bins.dtype == np.uint8 and
           ids.shape == bins.shape and np.all(ids[1:] > ids[:-1]) and ids[-1] < DOMAIN
           and np.bincount(bins,minlength=8).tolist() == meta["outside"]["counts"],
           "bad external ID archive")
    bad = forest.D.parent/"phase3c"/"results"/f"failed-{seed}.npy"
    failed = np.load(BytesIO(_read(bad,meta["failure_sha256"])), allow_pickle=False)
    _check(np.array_equal(failed,ids[bins==0]), "F0 failures and margins disagree")
    roots = forest.leaves(seed)
    index = {}
    for root, (g,lo,hi,count,*_) in enumerate(roots):
        start = len(index)
        for number in _members(g,lo,hi):
            _check(number not in index, "overlapping 3D roots")
            index[number] = root
        _check(len(index)-start == count, "root size mismatch")
    numbers = sorted(index)
    pos = np.searchsorted(ids,numbers)
    _check(np.all(pos < len(ids)) and np.array_equal(ids[pos],numbers), "roots outside mask complement")
    residual_bins = bins[pos].tolist()
    _check(residual_bins.count(0)==len(failed), "F0 wrong or tied outside 3D residual")
    extra = json.loads(_read(source/f"extra-{seed}.json",forest.MANIFESTS[seed][1]))
    old_outer = extra["levels"][-1]["bins"][3]
    inner = meta["inside"]["counts"]
    _check([x+y for x,y in zip(_hist(residual_bins),old_outer,strict=True)]
           == meta["outside"]["counts"], "3D positive bin counts changed")
    old = tuple(a+b for a,b in zip(inner,old_outer,strict=True))
    _check(not old[0] and sum(old)+len(index)==DOMAIN, "3D census")
    return tuple(numbers),tuple(index[x] for x in numbers),tuple(residual_bins),old


def _audit_rows(records, ids, roots, bins):
    """Audit disjointness and exact parent coverage before consulting F0.

    The unique first certifying row of each input determines its attribution.
    A later passing base child removes that child from net gain without
    deleting an inherited half certificate on its siblings.
    """
    levels = [[] for _ in range(5)]
    for row in records:
        _check(type(row) in (tuple,list) and len(row)==6,"ledger schema")
        root,d,opts,base,half,count = row
        _check(all(type(t) is int for t in (root,d,base,half,count)) and 0<=d<=4 and
               0<=base<=half<=1 and count>0 and root>=0,"ledger fields")
        _check(type(opts) in (list,tuple) and len(opts)==4 and
               all(type(xs) in (list,tuple) and xs and
                   all(type(t) is int and 0<=t<64 for t in xs) and len(xs)==len(set(xs))
                   for xs in opts) and prod(map(len,opts))==count, "cartesian product")
        levels[d].append(row)
    root_for = dict(zip(ids,roots,strict=True))
    bucket = dict(zip(ids,bins,strict=True))
    _check(len(root_for)==len(ids) and all(0<=x<8 for x in bins),"invalid expected population")
    active = dict.fromkeys(ids,-1)
    base_total = set()
    half_owner = {}
    old_size = DOMAIN-len(ids)
    strict = DOMAIN-bins.count(0)
    result = []
    for depth,rows in enumerate(levels):
        parents = dict.fromkeys(active.values(),0)
        inspected = len(active)
        following = {}
        before_base,before_half = len(base_total),len(half_owner)
        direct = direct_groups = direct_multi = direct_multi_groups = 0
        base_groups = half_groups = base_singles = half_singles = 0
        for idx,(root,_,opts,base,half,count) in enumerate(rows):
            parent = None
            if not base and half:
                direct_groups += 1
                direct += count
                if count>1:
                    direct_multi += count
                    direct_multi_groups += 1
            base_groups += base
            half_groups += half
            base_singles += base and count==1
            half_singles += half and count==1
            for x in product(*opts):
                number = _id(*x)
                _check(root_for.get(number)==root, "wrong residual root or illegal ID")
                found = active.pop(number,None)
                _check(found is not None, "overlap or split after termination")
                if parent is None:
                    parent = found
                    parents[parent] += 1
                _check(parent==found, "child mixes parents")
                if half:
                    if not bucket[number]:
                        raise ValueError(f"false acceptance at C-order ID {number}")
                    half_owner.setdefault(number,(depth,idx,count))
                if base:
                    base_total.add(number)
                elif count>1 and depth<4:
                    following[number]=idx
        _check(not active, "incomplete partition")
        _check(not depth or all(n==2 for n in parents.values()), "expected exactly two children")
        active = following
        _check(base_total <= half_owner.keys(), "lost a base decision")
        gain = half_owner.keys() - base_total
        gain_owner = {half_owner[x] for x in gain}
        single = sum(n==1 for _,_,n in gain_owner)
        def histogram(selection):
            return _hist(bucket[x] for x in selection)
        result.append(dict(depth=depth, groups=len(rows), inspected=inspected,
            base_pass_groups=base_groups, half_pass_groups=half_groups,
            base_pass_singletons=base_singles, half_pass_singletons=half_singles,
            base_new=len(base_total)-before_base, half_new=len(half_owner)-before_half,
            base_added=len(base_total), half_added=len(half_owner),
            base_total=old_size+len(base_total), half_total=old_size+len(half_owner),
            base_missed=strict-old_size-len(base_total), half_missed=strict-old_size-len(half_owner),
            base_bins=histogram(base_total), half_bins=histogram(half_owner),
            gain=len(gain), gain_bins=histogram(gain), gain_single=single,
            gain_multi=len(gain)-single, gain_groups=len(gain_owner),
            gain_multi_groups=len(gain_owner)-single,
            direct_gain_groups=direct_groups, direct_gain_inputs=direct,
            direct_gain_multi_groups=direct_multi_groups,direct_gain_multi=direct_multi,
            false_accepted=0))
    return result


def audit(seed, records):
    """Audit one complete seed, including the depth-4 descendants of F4 failures."""
    _check(type(seed) is int and seed in MARGIN_SHA, "unknown development seed")
    ids, roots, bins, old = _archive(seed)
    return dict(seed=seed, domain=DOMAIN,old_certified=sum(old),old_bins=list(old),
                f0_strict=DOMAIN-bins.count(0), residual_inputs=len(ids),
                residual_bins=_hist(bins),residual_roots=len(set(roots)),
                bin_upper_inclusive=list(UPPER), margin_sha256=MARGIN_SHA[seed],
                levels=_audit_rows(records,ids,roots,bins))
