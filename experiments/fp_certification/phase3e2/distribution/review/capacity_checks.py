"""Small exact certificates for CAPACITY M1-M3 and DENSE I5; synthetic objects only."""
from functools import cache
from itertools import combinations_with_replacement,product
from math import prod
from pathlib import Path
import json

from .algorithms import require


def simplex(k):
    return [(a,b,k-a-b) for a in range(k+1) for b in range(k+1-a)]


def mass(p,g):
    return sum(t for j,t in enumerate(p) if g>>j&1)


def language():
    # All three-point families containing the empty set. Extremal feasible
    # certificates will meet; a finite grid alone would not prove a continuous optimum.
    possible=[tuple(j for j in range(8) if code>>j&1) for code in range(1,256,2)]
    cases=bounded=0
    for B in possible:
        maximal=tuple(b for b in B if not any(b!=c and b&c==b for c in B))
        mixtures={tuple(sum(bool(g>>j&1) for g in mix) for j in range(3))
                  for mix in combinations_with_replacement(maximal,6)}
        weight={}
        for g in range(1,8):
            low=max(min(p[j] for j in range(3) if g>>j&1) for p in mixtures)
            high=min(max(mass(w,b) for b in B) for w in simplex(6) if mass(w,g)==6)
            require(low==high,"M1 dual mismatch")
            weight[g]=low
        for A in possible[1:]:
            rho=min(weight[g] for g in A if g)
            require((rho==6)==all(any(g&b==g for b in B) for g in A),"M1 containment")
            cases+=1
        for nu in ((0,1,2),(1,1,1)):
            for k in (2,3,4,6):  # cap k/2 times nu/3.
                source=[p for p in simplex(36) if all(p[i]<=6*k*nu[i] for i in range(3))]
                pay=[max(mass(p,g) for g in B) for p in source]
                for g in range(8):
                    lower=max(mass(p,g)-u for p,u in zip(source,pay,strict=True))
                    upper=36
                    for mu in mixtures:
                        d=[6*int(g>>i&1)-mu[i] for i in range(3)]
                        for u in d:
                            value=6*u+k*sum(nu[i]*max(0,d[i]-u) for i in range(3))
                            upper=min(upper,value)
                    require(lower==upper,(B,g,nu,k,"M2 dual mismatch",lower,upper))
                    bounded+=1
    return dict(family_pairs=cases,bounded_pairs=bounded)


def threshold():
    tests=0
    for den in range(1,33):
        for a in range(1,den+1):
            for b in range(min(a,den-a+1)):
                c=den-a-b
                for p in range(8,81):
                    # k=p/8. Interval endpoints multiplied by 2*den*p*8.
                    witness=max(2*a*64,den*p*8-p*p*c)<=min(2*b*p*p,den*p*8-c*64)
                    candidate=p*p*b>=64*a and p*(den-a+b)>=8*den
                    require(candidate==witness,"M3 crossing")
                    tests+=1
    return tests


@cache
def classes(size,L):
    """Unlabelled partitions of one product axis, one block per answer."""
    def visit(prefix):
        if len(prefix)==size:
            if max(prefix)>0:yield prefix
            return
        for j in range(min(L,max(prefix)+2)):
            yield from visit((*prefix,j))
    return tuple(visit((0,)))


def game(shapes,L,s):
    """Direct obstacle masks; condition on possible hidden layouts at every reply."""
    locations=[]
    initial=[]
    for i,x in enumerate(shapes):
        start=len(locations)
        locations.extend(tuple(z) for z in product(*(range(v) for v in x)))
        initial.append(((1<<len(locations))-1)^((1<<start)-1))
    @cache
    def moves(mask):
        active=[i for i in range(len(locations)) if mask>>i&1]
        for_d=set()
        for axis in range(len(locations[active[0]])):
            values=sorted({locations[i][axis] for i in active})
            if len(values)<=1:continue
            for code in classes(len(values),L):
                pieces=[0]*(max(code)+1)
                for i in active:
                    pieces[code[values.index(locations[i][axis])]]|=1<<i
                for_d.add(tuple(sorted(pieces)))
        return tuple(for_d)
    @cache
    def solve(active,locations_left,b):
        incumbent=sum(z.bit_count() for z in active)
        if b==0:return incumbent
        for x in active:
            rest=tuple(y for y in active if x!=y)
            for action in moves(x):
                worst=0
                for z in action:
                    for stays in (False,True):
                        candidates=tuple(p for p in locations_left if p&z and bool(p&(x^z))==stays)
                        if not candidates:continue
                        left=tuple(sorted(rest+(z,)+((x^z,) if stays else ())))
                        worst=max(worst,solve(left,candidates,b-1))
                incumbent=min(incumbent,worst)
        return incumbent
    policies={}
    for mask in range(1<<len(locations)):
        if mask.bit_count()>s:continue
        status=tuple(sorted(x for x in initial if x&mask))
        policies.setdefault(status,[]).append(mask)
    b0=s-len(shapes)+1
    r=[len(locations)-max(solve(x,tuple(data),b) for x,data in policies.items()) for b in (b0-1,b0)]
    return r,solve.cache_info().currsize


def potential(shape,L,t):
    @cache
    def count(sizes):
        best=0
        for i,n in enumerate(sizes):
            if n<2:continue
            for code in classes(n,L):
                options=[]
                for j in range(1+max(code)):
                    x=code.count(j)
                    a=sizes[:i]+(x,)+sizes[i+1:]
                    b=sizes[:i]+(n-x,)+sizes[i+1:]
                    if prod(b)<t:
                        options=[]
                        break
                    options.append(count(a)+count(b))
                if options:best=max(best,1+min(options))
        return best
    return count(shape)


def dense():
    conditions=states=0
    for shapes in (((4,),),((6,),),((2,2),),((3,2),),((3,),(3,)),((2,2),(4,)),((2,),(2,),(2,))):
        r=len(shapes)
        N=prod(shapes[0])
        for L in (2,3,4):
            caps=[sum(potential(shape,L,t) for shape in shapes) for t in range(1,N+1)]
            for s in range(r,r*N):
                actual,seen=game(shapes,L,s)
                predicted=max(i+1 for i,v in enumerate(caps) if v>=s-r+1)
                require(actual==[0,predicted],(shapes,L,s,actual,predicted))
                conditions+=1
                states+=seen
    return dict(geometries=conditions,states=states)


if __name__=="__main__":
    result=dict(M1_M2=language(),M3=threshold(),I5=dense())
    path=Path(__file__).with_name("capacity_checks.json")
    data=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if path.exists():require(path.read_text(encoding="utf8")==data,"capacity drift")
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(data)
    print(data)
