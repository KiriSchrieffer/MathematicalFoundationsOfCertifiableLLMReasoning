"""Independent finite challenges for the parent's sparse-obstruction theorem.

No import of the parent's enumeration code. Check a set of distinct final
partitions rather than dynamic programming with optimal substructure.
"""
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import argparse, json

from .. import rectangles as candidate
from .test_ferrers import rank


def require(ok,label):
    if not ok:
        raise AssertionError(label)


def q(s,k):
    # Simulate independently placing a unit item in a current smallest bin.
    bins=[0]*k
    for _ in range(s):
        bins[bins.index(min(bins))]+=1
    return sum(x*x for x in bins)


def challenge_rank():
    total=0
    checks=0
    max_size=5
    for t in range(1,max_size+1):
        # Rows containing the diagonal position.
        words=list(product((0,1),repeat=t))
        options=[[w for w in words if w[i]] for i in range(t)]
        thresholds=[None]+[q(t,k) for k in range(1,t+1)]
        for R in product(*options):
            total+=1
            r=rank(R)
            require(sum(map(sum,R))>=thresholds[r],(R,r))
            checks+=t-r+1
    return dict(diagonal_one_matrices=total,rank_caps=checks,max_size=max_size)


def challenge_weight():
    # For t=5 test all reduced cases u_ij+u_ji >= 1. For t<=4
    # include every pair, even before random-representative reduction.
    total=eligible=checks=0
    for t in range(1,6):
        limit=3 if t==5 else 4
        weights=[(w,sum(a*a for a in w)) for w in product(range(1,limit+1),repeat=t)]
        required={(s,c):q(s,c) for s in range(t,limit*t+1) for c in range(2,t+2)}
        index=list(combinations(range(t),2))
        cases=[(0,1),(1,0),(1,1)]+([(0,0)] if t<5 else [])
        for off in product(cases,repeat=len(index)):
            A=[[0]*t for _ in range(t)]
            for (i,j),(a,b) in zip(index,off,strict=True):
                A[i][j]=a
                A[j][i]=b
            total+=1
            r=max(2,rank(A),t-2)
            if t<=r:
                continue # diagonal suffices
            eligible+=1
            pairs=[(i,j,2-a-b) for (i,j),(a,b) in zip(index,off,strict=True) if a+b<2]
            for w,sq in weights:
                value=sq+sum(w[i]*w[j]*n for i,j,n in pairs)
                require(value>=required[sum(w),r],(A,r,w,value))
                checks+=1
    return dict(diagonal_zero_matrices=total,nontrivial_matrices=eligible,weighted_cases=checks)


def partitions(m,n,B):
    # Represent a leaf as a bit mask of cells. Cutting by a bit subset of full
    # rows or columns automatically restricts this mask to the current leaf.
    rowmask=[sum(1<<(i*n+j) for j in range(n)) for i in range(m)]
    colmask=[sum(1<<(i*n+j) for i in range(m)) for j in range(n)]
    cuts=[sum(sub) for axis in (rowmask,colmask)
          for count in range(1,len(axis)) for sub in combinations(axis[1:],count)]
    level={((1<<(m*n))-1,)}
    yield level
    for _ in range(B):
        nxt=set()
        for part in level:
            for i,block in enumerate(part):
                for split in cuts:
                    a=block&split
                    if 0<a<block:
                        nxt.add(tuple(sorted((*part[:i],*part[i+1:],a,block^a))))
        yield nxt
        level=nxt


def independently_apply(m,n,holes,t):
    leaves={}
    def visit(rows,cols,node):
        if type(node) is int:
            require(node in (0,1),"bad leaf")
            for cell in product(rows,cols):
                require(cell not in leaves,"overlap")
                require(not (node and cell in holes),"counterexample")
                leaves[cell]=node
            return
        axis,subset,left,right=node
        active=rows if axis==0 else cols
        subset=set(subset)
        require(axis in (0,1) and set()<subset<active,"bad action")
        if axis==0:
            visit(subset,cols,left)
            visit(active-subset,cols,right)
        else:
            visit(rows,subset,left)
            visit(rows,active-subset,right)
    visit(set(range(m)),set(range(n)),t)
    require(len(leaves)==m*n,"missing cell")
    def nodes(x):
        return 0 if type(x) is int else 1+nodes(x[2])+nodes(x[3])
    return nodes(t),m*n-sum(leaves.values())


def challenge_shapes():
    report=[]
    for m,n,b in ((1,1,2),(1,7,2),(2,4,4),(3,3,6),(3,4,6),(4,3,6),(4,4,4)):
        by_depth=list(partitions(m,n,b))
        masks=checks=0
        for s in range(min(m,n)+1):
            worst=[0]*(b+1)
            for holes in combinations(range(m*n),s):
                mask=sum(1<<i for i in holes)
                locations={divmod(i,n) for i in holes}
                masks+=1
                optimum=m*n
                for count,partitions_at_cost in enumerate(by_depth):
                    if optimum>s:
                        for rects in partitions_at_cost:
                            loss=sum(r.bit_count() for r in rects if mask&r)
                            optimum=min(optimum,loss)
                            if optimum==s:break
                    worst[count]=max(worst[count],optimum)
                    paid,loss=independently_apply(m,n,locations,candidate.construct(m,n,locations,count))
                    bound=candidate.loss(m,n,s,count)
                    require(paid<=count and optimum<=loss<=bound,(m,n,holes,count,paid,loss,bound))
                    if holes==tuple(i*(n+1) for i in range(s)):
                        require(optimum==bound,"matching did not attain maximum")
                    checks+=1
            require(worst==[candidate.loss(m,n,s,k) for k in range(b+1)],"max mismatch")
        report.append(dict(m=m,n=n,budget=b,partitions=list(map(len,by_depth)),
                           placements=masks,checks=checks))
    return report


def large_cases():
    rng=Random(7421)
    for _ in range(500):
        m,n=rng.randint(1,40),rng.randint(1,40)
        s=rng.randrange(min(m,n)+1)
        b=rng.randrange(2*s+4)
        loc={divmod(i,n) for i in rng.sample(range(m*n),s)}
        t=candidate.construct(m,n,loc,b)
        paid,missing=independently_apply(m,n,loc,t)
        bound=candidate.loss(m,n,s,b)
        require(paid<=b and missing<=bound,"large test failed")
    return dict(max_axis=40,seed=7421,samples=500)


def report():
    return dict(hash=sha256(Path(candidate.__file__).read_bytes()).hexdigest(),
                rank=challenge_rank(),weight=challenge_weight(),
                enumeration=challenge_shapes(),larger=large_cases())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    answer=report()
    out=Path(__file__).parent/"results"/"matching_audit.json"
    if args.write:
        with out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(answer,f,indent=2)
            f.write("\n")
    else:
        require(answer==json.loads(out.read_bytes()),"audit drift")
    print(answer)
