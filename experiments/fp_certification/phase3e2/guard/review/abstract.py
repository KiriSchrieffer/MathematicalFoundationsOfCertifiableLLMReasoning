"""Exact finite mask enumeration. No ranks, training files or guard imports."""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product


def need(x):
    if not x:
        raise ArithmeticError("finite-set claim disproved")


class Grid:
    def __init__(self,sizes):
        self.vertices=list(product(*(range(n) for n in sizes)))
        self.whole=(1<<len(self.vertices))-1
        self.slabs=[[sum(1<<a for a,x in enumerate(self.vertices) if x[i]==t)
                    for t in range(n)] for i,n in enumerate(sizes)]
        self.root_cuts=[]
        for i,splits in enumerate(self.slabs):
            for mask in range(1,(1<<len(splits))-1):
                if mask&1:
                    first=sum(x for bit,x in enumerate(splits) if mask>>bit&1)
                    self.root_cuts.append((i,first,self.whole^first))
        self.fixed=[]
        for b in range(len(sizes)+1):
            aspects=[]
            for selected in combinations(range(len(sizes)),b):
                for bundle in product(*(self.slabs[j] for j in selected)):
                    cell=self.whole
                    for s in bundle:
                        cell&=s
                    aspects.append(cell)
            self.fixed.append(aspects)
        self.splits=lru_cache(None)(self._split)

    def _split(self,cell):
        return tuple({(min(a&cell,b&cell),max(a&cell,b&cell)) for _,a,b in self.root_cuts
                      if a&cell and b&cell})

    def reach(self,allowed):
        @lru_cache(None)
        def recursive(box,r):
            if not box&~allowed:
                return box
            if r==0:
                return 0
            answer=0
            for pair in self.splits(box):
                for child in pair:
                    answer|=recursive(child,r-1)
            return answer
        estimates=[]
        attainable=0
        for r,slices in enumerate(self.fixed):
            for part in slices:
                if not part&~allowed:
                    attainable|=part
            need(attainable==recursive(self.whole,r))
            estimates.append(attainable)
        need(estimates[-1]==allowed)
        return estimates


def sweep(sizes):
    """All F subset U point masks, all legal paired root cuts and depths."""
    space=Grid(sizes)
    X=space.whole
    stats=Counter()
    for U in range(X+1):
        reach=space.reach(U)
        stats["reach_cases"]+=len(reach)
        for F in _subsets(U):
            stats["support_pairs"]+=1
            if U==X:
                continue
            rows=[sum(a for a in row if not a&~F) for row in space.slabs]
            opportunities=[]
            possible=[]
            for i,a,b in space.root_cuts:
                stats["decision_cases"]+=1
                p=0
                for child in (a,b):
                    if not child&~F:
                        p|=child
                    elif not child&~U:
                        break
                else:
                    opportunities.append((i,p))
                    possible.append(p)
                    continue
                stats["ambiguous"]+=1
            for i,old in opportunities:
                candidate=rows[i] if old else max(rows,key=int.bit_count)
                best=max(v.bit_count() for v in possible if not old&~v)
                need(not old&~candidate)
                need(candidate.bit_count()==best)
                need(not candidate&~F)
                need((X^candidate)&~U)
                if candidate:
                    need(candidate!=X)
                if candidate!=old:
                    stats["strict_updates"]+=1
                    if old.bit_count()==1:
                        stats["single_to_multi"]+=1
                    if old:
                        need(candidate.bit_count()>old.bit_count())
                        need(all(i==j for j,c in enumerate(rows) if not old&~c))
                    else:
                        stats["both_blocked_to_live"]+=1
                elif not old:
                    stats["no_safe_slab"]+=1
            for r,cover in enumerate(reach):
                if r==0:
                    continue
                for live in set(rows):
                    stats["finite_stops_tested"]+=1
                    blocked=X^live
                    if not blocked&cover:
                        stats["legal_finite_stops"]+=1
                        # Positions allowed at singleton resolution can be
                        # impossible to reach before the fixed horizon.
                        if blocked&U:
                            stats["finite_beyond_permanent"]+=1
                    elif not blocked&U:
                        raise ArithmeticError("permanent obstruction unsound")
    need(stats["support_pairs"]==3**len(space.vertices))
    need(stats["decision_cases"]==stats["ambiguous"]+sum(
        1 for U in range(X) for F in _subsets(U) for i,a,b in space.root_cuts
        if (not a&~F or a&~U) and (not b&~F or b&~U)))
    return dict(sizes=list(sizes),**stats)


def _subsets(mask):
    x=mask
    while True:
        yield x
        if not x:
            break
        x=(x-1)&mask


def full():
    return [sweep(n) for n in ((4,),(5,),(2,2),(2,3),(3,3),(2,2,2))]
