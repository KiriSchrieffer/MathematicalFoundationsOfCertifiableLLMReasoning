"""Independent exhaustive small-tree search and split-rank checks."""
from functools import lru_cache
from itertools import product, combinations
from random import Random
import unittest

from experiments.fp_certification.phase3e2.diagnostics.ferrers import (
    Matrix, optimum, depth_support, forest_curve,
)


def naive(a,w):
    """All binary axis splits, no sorting, geometric or Monge assumptions."""
    @lru_cache(None)
    def solve(x,y):
        count=sum(a[i][j] for i in x for j in y)
        if not count or count==len(x)*len(y):
            return {(0,0):sum(w[i][j]*a[i][j] for i in x for j in y)}
        opts={(0,0):0}
        for dim,domain in enumerate([x,y]):
            for mask in range(1,1<<(len(domain)-1)):
                left=tuple(s for i,s in enumerate(domain) if (mask>>i)&1)
                right=tuple(s for s in domain if s not in left)
                first=solve(left,y) if not dim else solve(x,left)
                second=solve(right,y) if not dim else solve(x,right)
                for (r1,c1),v1 in first.items():
                    for (r2,c2),v2 in second.items():
                        key=(r1+r2+int(dim==0),c1+c2+dim)
                        opts[key]=max(opts.get(key,0),v1+v2)
        return {key:v for key,v in opts.items() if not any(
            other!=key and other[0]<=key[0] and other[1]<=key[1] and val>=v
            for other,val in opts.items())}
    return solve(tuple(range(len(a))),tuple(range(len(a[0]))))


def rank(a):
    """Integer row elimination on rows; divide by no possibly-zero values."""
    rows=[list(row) for row in a]
    result=0
    for c in range(len(rows[0])):
        i=next((r for r in range(result,len(rows)) if rows[r][c]),None)
        if i is None:
            continue
        rows[i],rows[result]=rows[result],rows[i]
        pivot=rows[result]
        for r in range(result+1,len(rows)):
            if rows[r][c]:
                rows[r]=[x*pivot[c]-rows[r][c]*y for x,y in zip(rows[r],pivot,strict=True)]
        result+=1
    return result


def corners(a):
    best=0
    turns=[]
    for r,row in enumerate(a):
        degree=max((i+1 for i,x in enumerate(row) if x),default=0)
        if degree>best:
            turns.append((r,degree))
            best=degree
    return turns


def check_rank(a):
    turns=corners(a)
    if not turns:
        return
    k=len(turns)
    first=int(turns[0][0]==0)
    last=int(turns[-1][1]==len(a[0]))
    if (rank(a)<k or rank([[1-x for x in row] for row in a])<k+1-first-last or
        rank([list(row)+[1] for row in a])<k+1-first or
        rank([list(col)+[1] for col in zip(*a)])<k+1-last):
        raise ArithmeticError(a)


def compare(a,w):
    fm=Matrix(a,w)
    candidates=fm.plans()
    exact=naive(a,w)
    # For each nondominated cost pair the two-coordinate optimum agrees.
    for (r,c),value in exact.items():
        if optimum(candidates,row_budget=r,col_budget=c).value!=value:
            raise ArithmeticError((a,w,r,c,value))
    for p in candidates:
        total=0
        used=set()
        for take,row,col in fm.leaves(p):
            for i,j in product(row,col):
                if (i,j) in used or (take and not a[i][j]):
                    raise ArithmeticError("overlap, or invalid rectangle")
                used.add((i,j))
                if take:
                    total+=w[i][j]
        if total!=p.value or len(used)!=fm.m*fm.n:
            raise ArithmeticError("incomplete or incorrect value")
        bound=max(v for (r,c),v in exact.items() if r<=p.rows and c<=p.cols)
        if bound<p.value:
            raise ArithmeticError("unattainable candidate")
    for wr,wc in ((0,1),(3,0),(1,1),(2,7),(4,3)):
        for b in range(10):
            want=max(v for (r,c),v in exact.items() if r*wr+c*wc<=b)
            if optimum(candidates,b,row_weight=wr,col_weight=wc).value!=want:
                raise ArithmeticError("incorrect weighted objective")


class GeometryTests(unittest.TestCase):
    def test_rank_every_3x3(self):
        for x in product((0,1),repeat=9):
            check_rank((x[:3],x[3:6],x[6:]))

    def test_all_3x3(self):
        rng=Random(442)
        n=0
        for x in product((0,1),repeat=9):
            table=[x[:3],x[3:6],x[6:]]
            if any(any(s and not t for s,t in zip(p,q)) and
                   any(t and not s for s,t in zip(p,q)) for p,q in combinations(table,2)):
                with self.assertRaises(ValueError):
                    Matrix(table)
                continue
            n+=1
            compare(table,[[rng.randrange(8) for _ in range(3)] for _ in range(3)])
        self.assertEqual(n,230)

    def test_weights_and_permutations(self):
        rng=Random(8794)
        for _ in range(90):
            n,m=rng.randrange(1,5),rng.randrange(1,5)
            deg=[rng.randrange(m+1) for _ in range(n)]
            order=rng.sample(range(m),m)
            a=[[int(c<d) for c in order] for d in deg]
            w=[[rng.randrange(13) for c in order] for d in deg]
            compare(a,w)

    def test_arbitrary_subsets_are_necessary(self):
        a=[[1],[0],[1]]
        plan=optimum(Matrix(a).plans(),1)
        self.assertEqual(plan.value,2)
        # A fixed-order threshold cut cannot put both endpoints together.
        self.assertTrue(all(any(not a[k][0] for k in range(3)
                               if (k<cut)==(opposite<cut))
                            for cut,opposite in ((1,2),(2,0))))
        with self.assertRaises(ValueError):
            Matrix(a,[[1],[1],[-1]])

    def test_deferring_positive_gain(self):
        mm=Matrix([[0,0],[1,0]])
        ps=mm.plans()
        self.assertEqual([optimum(ps,k).value for k in range(3)],[0,0,1])
        self.assertEqual(forest_curve([[0,0,1],[0,2]]),[0,2,2,3])
        self.assertEqual(depth_support((1,0),[(0,0),(1,1)],[[0,1],[0,1]]),(0,1))

if __name__=="__main__":
    unittest.main()
