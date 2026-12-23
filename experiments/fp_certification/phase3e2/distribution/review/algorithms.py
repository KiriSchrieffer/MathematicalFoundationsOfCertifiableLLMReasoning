"""Finite rank policies on nonempty low-symbol supports; no experiment imports.

Each set of symbols is a nonzero subset bitmask e in [1, 2**m).
A family of sets is represented below by a tuple of those masks.
A policy is (order in increasing rank, binary color word in that order).
"""
from itertools import groupby


def require(condition,message):
    if not condition:raise ValueError(message)


def flips(policy):
    seq=policy[1]
    return sum(i!=j for i,j in zip(seq,seq[1:]))


def holds(policy,edge):
    seq,status=policy
    for u,yes in zip(reversed(seq),reversed(status),strict=True):
        if edge>>u&1:return bool(yes)
    raise ValueError("nonempty in-domain support required")


def support(m,n):
    return tuple(e for e in range(1,1<<m) if e.bit_count()<=n)


def signature(m,policy):
    seq,status=policy
    target=set()
    earlier=[]
    for a,color in zip(seq,status,strict=True):
        if color:
            target.add(1<<a)
            for b in earlier:target.add((1<<a)|(1<<b))
        earlier.append(a)
    return frozenset(target)


def isolates(mask,family):
    seen=0
    for edge in family:
        if not edge & ~mask:seen|=edge
    return mask&~seen


def layers(m,bad,want,initial):
    """Greedy saturation, descending ranks. Return None exactly on a joint core."""
    remaining=(1<<m)-1
    order=[]
    colors=[]
    phase=initial
    empty=False
    while remaining:
        block=isolates(remaining,bad if phase else want)
        if not block:
            if empty:return None
            empty=True
        else:
            empty=False
            remaining^=block
            while block:
                low=block&-block
                block^=low
                order.append(low.bit_length()-1)
                colors.append(phase)
        phase=1-phase
    return tuple(reversed(order)),tuple(reversed(colors))


def feasible(m,bad,want,budget=None):
    answers=[q for e in (0,1) if (q:=layers(m,bad,want,e)) is not None]
    if not answers:return None
    policy=min(answers,key=flips)
    if budget is not None and flips(policy)>budget:return None
    return policy


def bounded_maximal(m,bad,seed,budget):
    want=set(signature(m,seed))
    for e in support(m,2):
        if e in want:continue
        if feasible(m,bad,want|{e},budget) is not None:want.add(e)
    return feasible(m,bad,want,budget)


def blocks(policy):
    order,colors=policy
    start=0
    out=[]
    for color,items in groupby(colors):
        end=start+len(list(items))
        out.append((color,order[start:end]))
        start=end
    return out


def improvements(policy):
    """Every listed local move adds exactly one unary or binary signature bit."""
    parts=blocks(policy)
    left=[]
    for j,(color,vs) in enumerate(parts):
        if j==0 and not color:
            for v in vs:
                nxt=[(1,(v,)),(0,tuple(t for t in vs if t!=v)),*parts[1:]]
                yield 1<<v,0,v,flatten(nxt)
        if color and j+1<len(parts):
            pending=parts[j+1][1]
            for a in vs:
                for b in pending:
                    nxt=[*parts[:j],(1,tuple(t for t in vs if t!=a)),(0,(b,)),
                         (1,(a,)),(0,tuple(t for t in pending if t!=b)),*parts[j+2:]]
                    prefix=sum(1<<x for x in left+list(vs)+[b])
                    yield (1<<a)|(1<<b),prefix^(1<<a),a,flatten(nxt)
        left+=list(vs)


def flatten(parts):
    return (tuple(x for _,group in parts for x in group),
            tuple(c for c,group in parts for _ in group))


def local_maximal(start,can_take):
    """Full-budget maximal enlargement using just one rank test per new candidate.

    can_take(a, predecessors_mask) is an implicit single-rank oracle. Each
    attempted signature is queried once. Reviving a rejected bit is impossible.
    """
    answer=start
    asked=set()
    while True:
        changed=False
        for e,prefix,a,proposed in improvements(answer):
            if e in asked:continue
            asked.add(e)
            if can_take(a,prefix):
                answer=proposed
                changed=True
                break
        if not changed:return answer,asked


def oracle(bad):
    def can_take(x,prior):
        available=prior|(1<<x)
        return not any((e>>x&1) and not e&~available for e in bad)
    return can_take
