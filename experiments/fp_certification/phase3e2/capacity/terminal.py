"""Overlay F4 saturation on a previously verified F4 + H tree.

The tree must have been fully verified, including coverage, disjointness,
model, parents, and child geometry. No prior certificate is revoked. Only
unproved terminal cells with at least two members need the proposal step.
"""
from math import prod
from collections import Counter

from .frontier import _bits, _chains, classify


def residual(records,depth=4):
    """Visit terminal nonaccepted cells with their depth-zero owner index."""
    k=0
    ancestors=[]
    for d in range(depth+1):
        nxt=[]
        n=0
        while k<len(records) and records[k][1]==d:
            root,_,axes,base,half,count,*_=records[k]
            if not (0<=base<=half<=1 and count>0 and count==prod(map(len,axes))):
                raise ValueError("bad acceptance metadata")
            owner,inherited=ancestors[n] if d else (n,False)
            if d<depth and count>1 and not base:
                nxt.append((owner, inherited or half))
                nxt.append((owner, inherited or half))
            elif not (inherited or half):
                yield owner,k,axes,count
            n+=1
            k+=1
        if d and n!=len(ancestors):
            raise ValueError("wrong sibling count")
        ancestors=nxt
    if k!=len(records):
        raise ValueError("unexpected depth")


def _restricted(cell,axes):
    root,base,indices,m=cell
    local=[]
    for original,idx,axis in zip(base,indices,axes,strict=True):
        tokens=dict(zip(original,idx,strict=True))
        local.append([tokens[t] for t in axis])
    return root,axes,local,m


def overlay(cells,edge,records,threshold=16,depth=4,keep_negative=False):
    """Fresh application on the same edge table; no archive or F0 input.

    Return (new_positive, unresolved, counts). Entries are pairs of
    (record_index, list_of_four_token_axes). If keep_negative=False the
    unresolved list is deliberately not materialized.
    """
    positives=[]
    negatives=[]
    counts=Counter()
    for owner,k,axes,count in residual(records,depth):
        counts["visited"]+=1
        counts["inputs"]+=count
        if count==1:
            counts["singles"]+=1
            if keep_negative:
                negatives.append((k,axes))
            continue
        sub=_restricted(cells[owner],axes)
        answer=classify(sub,edge,threshold)
        counts["checked"]+=1
        counts["boxes"]+=len(answer["positive"])
        counts["accepted"]+=answer["covered"]
        counts["parents_with_gain"]+=bool(answer["covered"])
        positives.extend((k,g) for g in answer["positive"])
        if keep_negative:
            negatives.extend((k,g) for g in answer["unproved"])
    return positives,negatives,dict(counts)


def _compact(rows):
    """Disjoint positive groups in a restricted two-axis row bitmask."""
    pos=[]
    for chain in _chains(rows):
        for mask,group in chain:
            pos.append((group,_bits(mask)))
    return pos


def overlay_saved(records,evidence,depth=4):
    """Independent historical path. Restrict earlier table masks, no F0.

    Returned proposals still need positive verification from the weights.
    """
    pos=[]
    single=dict(evidence["flat"])
    pairs={x["cell"]:x for x in evidence["entries"]}
    stats=Counter()
    for owner,k,axes,count in residual(records,depth):
        stats["leaves"]+=1
        stats["inputs"]+=count
        stats["multileaves"]+=count>1
        original=records[owner][2]
        offset=[]
        for x,a in zip(axes,original,strict=True):
            mapping={t:i for i,t in enumerate(a)}
            offset.append([mapping[t] for t in x])
        if owner in single:
            i=next((i for i,t in enumerate(original) if len(t)>1),0)
            selected=[t for t,j in zip(axes[i],offset[i],strict=True) if single[owner]>>j&1]
            if selected:
                group=[list(t) for t in axes]
                group[i]=selected
                pos.append((k,group))
                stats["parents_with_gain"]+=1
            continue
        rec=pairs[owner]
        i,j=rec["i"],rec["j"]
        rows=[sum(((rec["rows"][u]>>v)&1)<<b for b,v in enumerate(offset[j]))
              for u in offset[i]]
        if any(rows):
            stats["parents_with_gain"]+=1
            stats["nested"]+=len(_chains(rows))==1
            stats["two_free"]+=len(axes[i])>1 and len(axes[j])>1
            if count==1:
                raise ArithmeticError("unresolved singleton is already F4-positive")
            for row,col in _compact(rows):
                group=[list(t) for t in axes]
                group[i]=[axes[i][q] for q in row]
                group[j]=[axes[j][q] for q in col]
                pos.append((k,group))
    stats["positive_boxes"]=len(pos)
    stats["new_inputs"]=sum(prod(map(len,g)) for _,g in pos)
    stats["positive_singletons"]=sum(prod(map(len,g))==1 for _,g in pos)
    return pos,dict(stats)
