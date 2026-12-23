"""Exact representation budget for the aggregated rank-interval language."""
from collections import Counter
from itertools import chain
from math import comb


def weights(k,v):
    return [[comb(k-1,n)*(x**n-(x-1)**n) for x in range(1,v)] for n in range(k)]


def run_items(bits,areas):
    """Yield the purchase price, mass and rank range of each maximal positive run."""
    if len(bits)!=len(areas) or len(bits)==0:raise ValueError("empty rank row")
    begin=0
    count=0
    for pos,(bit,a) in enumerate(zip(bits,areas,strict=True)):
        if type(a) is not int or a<=0 or bit not in (0,1):raise ValueError("invalid rank")
        if bit:
            if not count:begin=pos
            count+=a
        if count and (not bit or pos==len(bits)-1):
            end=pos+int(bool(bit))
            yield int(begin>0)+int(end<len(bits)),count,(begin,end)
            count=0


def chains(unit,double):
    """Two nonanticipating schedules, one optimal at each odd or even interrupt."""
    unit=sorted(unit,reverse=True)
    double=sorted(double,reverse=True)
    if any(type(a) is not int or a<0 for a in chain(unit,double)):raise ValueError("invalid benefit")
    def path(odd):
        singles=unit.copy()
        values=[0]
        if odd:values.append(singles.pop(0) if singles else 0)
        if len(singles)%2:singles.append(0)
        i=j=0
        while i<len(singles) or j<len(double):
            if j==len(double) or (i<len(singles) and singles[i]+singles[i+1]>=double[j]):
                values.append(values[-1]+singles[i])
                values.append(values[-1]+singles[i+1])
                i+=2
            else:
                values.append(values[-1])
                values.append(values[-1]+double[j])
                j+=1
        return values
    size=len(unit)+2*len(double)+1
    a,b=path(False)[:size],path(True)[:size]
    return [x if i%2==0 else y for i,(x,y) in enumerate(zip(a,b,strict=True))],a,b


class Ledger:
    """Aggregate returns only, unrelated to how expensive table discovery is."""
    def __init__(self):
        self.free=0
        self.unit=[]
        self.double=[]
        self.counts=Counter()

    def add(self,bits,areas):
        for price,gain,_ in run_items(bits,areas):
            self.counts[price]+=1
            if price==0:self.free+=gain
            elif price==1:self.unit.append(gain)
            else:self.double.append(gain)

    def finish(self):
        opt,e,o=chains(self.unit,self.double)
        return dict(free=self.free,counts={str(i):self.counts[i] for i in range(3)},cut_count=len(opt)-1,
                    optimal=opt,even=e,odd=o)
