"""Small complete simulations using abstract scores and actual integer networks."""
import unittest
from fractions import Fraction
from itertools import combinations, permutations, product
from math import prod
from random import Random

from .frontier import solve, classify, _chains, _curve
from .sequence import stream, _solve_order
from .sandwich import envelope


def encode(rows,m):
    n=len(rows)
    x=[[-2*int(i==j) for j in range(n)] for i in range(n)]
    y=[[1+2*((row>>j)&1) for row in rows] for j in range(m)]
    return x,y


def brute(rows,m,k,disjoint):
    n=len(rows)
    rectangles=set()
    for mask in range(1,1<<n):
        shared=(1<<m)-1
        repeat=0
        for i in range(n):
            if mask>>i&1:
                shared &= rows[i]
                repeat |= 1<<(m*i)
        selected=shared
        while selected:
            rectangles.add(repeat*selected)
            selected=(selected-1)&shared
    states={0}
    curve=[0]
    for _ in range(k):
        states=states | {s|r for s in states for r in rectangles if not disjoint or not (s&r)}
        curve.append(max(x.bit_count() for x in states))
    return curve


def occupancy(boxes,rows,m):
    union=set()
    for source,target in boxes:
        if not source or not target:
            raise AssertionError("empty box")
        for u,v in product(source,target):
            if (u,v) in union or v>=m or not rows[u]>>v&1:
                raise AssertionError("bad witness")
            union.add((u,v))
    return union


def at(values,i):
    return values[min(i,len(values)-1)]


class CapacityTests(unittest.TestCase):
    def test_complete_three_by_three(self):
        for rows in product(range(8),repeat=3):
            left,right=encode(rows,3)
            oracle=brute(rows,3,3,True)
            overlapped=brute(rows,3,3,False)
            plan=solve(left,right,1)
            self.assertEqual(tuple(plan["rows"]),rows)
            limits=envelope(left,right,1)
            w=max(1,plan["width"])
            self.assertEqual(plan["support"],oracle[-1])
            prefixes=stream(rows)
            self.assertEqual(prefixes["optimal_curve"],plan["lower"])
            self.assertEqual(len(occupancy(prefixes["positive"],rows,3)),oracle[-1])
            for k in range(4):
                result=solve(left,right,1,k)
                selected=occupancy(result["positive"],rows,3)
                negative=occupancy(result["unproved"],[7]*3,3)
                self.assertEqual(len(selected),result["covered"])
                self.assertEqual(len(selected|negative),9)
                self.assertFalse(selected&negative)
                self.assertLessEqual(at(limits["lower"],k),oracle[k])
                self.assertLessEqual(oracle[k],overlapped[k])
                self.assertLessEqual(overlapped[k],at(limits["upper"],k))
                self.assertLessEqual(at(plan["lower"],k),oracle[k])
                self.assertLessEqual(overlapped[k],at(plan["upper"],k))
                self.assertLessEqual(overlapped[k],w*at(plan["lower"],k))
                self.assertLessEqual(overlapped[k],at(plan["lower"],k*w))
                if w==1:
                    self.assertEqual(at(plan["lower"],k),oracle[k])
                    self.assertEqual(at(prefixes["covered"],k),len(occupancy(prefixes["positive"][:k],rows,3)))

    def test_universal_order_vs_permutations(self):
        rng=Random(292)
        for length in range(1,7):
            for _ in range(5):
                layers=[rng.randrange(1,6) for _ in range(length)]
                heights=list(sorted(rng.sample(range(1,22),length)))
                rows=[(1<<height)-1 for height,b in zip(heights,layers,strict=True) for _ in range(b)]
                found=stream(rows)
                norms=found["optimal_curve"]
                achieved=min(Fraction(c,n) for c,n in zip(found["covered"][1:],norms[1:],strict=True))
                def value(order):
                    picked=set()
                    result=Fraction(1)
                    for k,j in enumerate(order):
                        picked.add(j)
                        area=sum(layers[t]*max([0]+[heights[h] for h in picked if h<=t])
                                 for t in range(length))
                        result=min(result,Fraction(area,norms[k+1]))
                    return result
                self.assertEqual(achieved,max(map(value,permutations(range(length)))))

    def test_sandwich_order(self):
        rng=Random(8011)
        for _ in range(100):
            matrix=[rng.getrandbits(8) for _ in range(10)]
            A,B=encode(matrix,8)
            order=rng.sample(range(10),10)
            res=envelope(A,B,1,order=order)
            for h,u in enumerate(order):
                lower=sum(1<<i for i,s in enumerate(res["inner_starts"]) if s<=h)
                upper=sum(1<<i for i,s in enumerate(res["outer_starts"]) if s<=h)
                self.assertFalse(lower & ~matrix[u])
                self.assertFalse(matrix[u] & ~upper)

    def test_uncertain_atoms_are_not_a_capacity_gap_bound(self):
        for n in range(3,17):
            # G misses precisely (row 2, column n). A former assumption
            # C+(k)-C-(k)<=|G+ - G-| fails under a fixed rectangle budget.
            A=[[1],[0]]+[[1]]*(n-2)
            B=[[1]]*(n-1)+[[0]]
            result=envelope(A,B,1,order=range(n))
            self.assertEqual(result["uncertain"],2)
            self.assertEqual(result["upper"][1]-result["lower"][1],n)
            self.assertEqual(result["damage"][1],n)

    def test_error_transfer_profile(self):
        rng=Random(802)
        for _ in range(80):
            n,m=7,6
            rows=[rng.getrandbits(m) for _ in range(n)]
            out=envelope(*encode(rows,m),1)
            d=[sum(lo>i>=hi for lo,hi in zip(out["inner_starts"],out["outer_starts"],strict=True))
               for i in range(n)]
            for k,val in enumerate(out["damage"]):
                exact=max(sum((b-a)*d[a] for a,b in zip(S,(*S[1:],n)))
                          for c in range(k+1) for S in combinations(range(n),c))
                self.assertEqual(val,exact)

    def test_arbitrary_arity_and_token_map(self):
        axes=[[3,5],[1,4],[6],[6]]
        keys=[[0,1],[2,3],[4],[5]]
        scores=[[0]*7 for _ in range(6)]
        scores[0][:6]=[9]*6
        scores[1][:6]=[11]*6
        scores[2][:6]=[7]*6
        scores[3][:6]=[5]*6
        cell=(7,axes,keys,6)
        result=classify(cell,scores)
        self.assertEqual(result["covered"],3)
        self.assertEqual(len(result["positive"]),2)
        covered={x for box in result["positive"] for x in product(*box)}
        self.assertEqual(covered,set(product(*axes))-{(3,4,6,6)})
        scores[0][0]=0.0
        with self.assertRaises(TypeError):
            classify(cell,scores)

    def test_tight_multichain(self):
        for w in range(2,8):
            common=(1<<128)-1
            rows=[common|(1<<(128+i)) for i in range(w)]
            a,b=encode(rows,128+w)
            v=solve(a,b,1,1)
            self.assertEqual(v["width"],w)
            self.assertEqual(v["covered"],129)
            self.assertGreaterEqual(128*w,v["covered"]*w*0.99)

    def test_three_corner_bound(self):
        # Monotone widths X, Y after grouping equal rows. Check rationally.
        for a,b,c in combinations(range(1,14),3):
            for x,y,z in combinations(range(1,14),3):
                chain=[((1<<x)-1,range(c-b)),((1<<y)-1,range(b-a)),((1<<z)-1,range(a))]
                optimal,seq,greedy=_solve_order(chain,3)
                value=0
                for k,(_,us,vs) in enumerate(seq,1):
                    value+=len(us)*len(vs)
                    ratio=Fraction(value,optimal[k])
                    self.assertGreaterEqual(ratio,Fraction(9,10))
                    self.assertGreaterEqual(8*ratio**3-4*ratio**2-4*ratio+1,0)
                    rg=Fraction(greedy[k],optimal[k])
                    self.assertGreaterEqual(rg,Fraction(5,6))
                    self.assertGreaterEqual(8*rg**2-8*rg+1,0)


if __name__=="__main__":
    unittest.main()
