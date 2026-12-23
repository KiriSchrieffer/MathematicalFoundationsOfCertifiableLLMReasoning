from fractions import Fraction as F
from random import Random
from unittest import TestCase
from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3c import arithmetic as fp
from experiments.fp_certification.phase3e2.numerics import denominator_states as states,denominator_check as check

I=fp.ONE
e=I>>24


def _unit(i,j,v):
    return [[v*int(i==x and j==y) for y in range(4)] for x in range(4)]


def flip_network(sign=1):
    return dict(E=[[-17*I,0,0,0],[-18*I,0,0,0],[0,I,0,I]],P=[[0]*4 for _ in range(2)],
                Q=_unit(1,0,2*I),K=_unit(0,0,I),V=_unit(1,0,I),O=_unit(0,0,I),
                U=[[0,0,sign*v] for v in (I,-I,0,e//2)])


def nonmonotone():
    h=ref.exp_negative(-18*I)
    bias=(h<<25)-I+e//2
    return dict(E=[[-18*I,0,-(I<<25),0],[0,I,I,bias]],P=[[0]*4 for _ in range(2)],
                Q=_unit(1,0,2*I),K=_unit(0,0,I),V=_unit(2,3,I),O=_unit(3,3,I),
                U=[[0,int(i==3)*I] for i in range(4)])


def binary_nonmonotone():
    h=ref.exp_negative(-17*I)
    bias=(h<<25)-3*I//2+e
    return dict(E=[[0,0,3*I//2,0],[-17*I,0,-(I<<25),0],[-128*I,I,0,bias]],
                P=[[0]*4 for _ in range(5)],Q=_unit(1,0,2*I),K=_unit(0,0,I),
                V=_unit(2,3,I),O=_unit(3,3,I),U=[[0,0,int(i==3)*I] for i in range(4)])


def trace(w,x):
    r,s,v=fp.front(w)
    q=x[-1]
    h=tuple(ref.exp_negative(ref.rn(s[q][i][t])) for i,t in enumerate(x))
    slots=[row[t] for row,t in zip(v,x,strict=True)]
    def classify(d):
        p=states.probabilities(h,d)
        z=[ref.dot(p,col) for col in zip(*slots)]
        y=ref.add(r[q],ref.linear(z,w["O"]))
        output=ref.linear(y,w["U"])
        return output[q]-max(output[:q])
    return h,classify


class DenominatorTests(TestCase):
    def test_actual_counterfactual(self):
        for sign in (1,-1):
            w=flip_network(sign)
            for t in (0,1):
                x=[t,2]
                h,f=trace(w,x)
                self.assertEqual(h[-1],I)
                self.assertEqual(ref.total(h),I)
                self.assertEqual(f(I),sign*(e//2))
                self.assertEqual(f(sum(h)),sign*(e//2)*(1 if t else -1))
                self.assertEqual(f(I),fp.forward(w,x)[2])

    def test_corners_can_miss(self):
        w=nonmonotone()
        h,f=trace(w,[0,1])
        p=states.candidates(h)
        self.assertTrue(check.verify(h,p))
        lo,hi=states.limits(h)
        self.assertEqual((f(lo),f(hi)),(e//2,e//2))
        self.assertEqual(f(I+3*e//4),-e//2)
        self.assertEqual(min(f(d) for vec,d in p),-e//2)
        self.assertEqual(fp.forward(w,[0,1])[1],e//2)

    def test_adversarial(self):
        h=(I,fp.exp_neg(-17*I))
        p=states.candidates(h)
        self.assertGreater(len(p),1)
        self.assertTrue(check.verify(h,p))
        for bad in (p[1:],p[:-1],p+p[-1:],p[::-1],p[:-1]+((p[-1][0],0),)):
            with self.assertRaises(ValueError):
                check.verify(h,bad)

    def test_binary_counterfactual(self):
        w=binary_nonmonotone()
        h,f=trace(w,[0,1,2,2,2])
        lo,hi=states.limits(h)
        self.assertTrue(lo==I and I+4*e<=hi<I+6*e)
        self.assertEqual([f(I+n*e) for n in (0,2,4)],[e,-e,e])
        z={states.probabilities(h,I+n*e) for n in (0,2,4)}
        usable={v for v,d in states.candidates(h) if check.contains_binary(h,v)}
        self.assertEqual(z,usable)

    def test_simultaneous_ties_need_the_point_itself(self):
        h=(I,I,3,1)
        p=states.candidates(h)
        self.assertTrue(check.verify(h,p))
        v=states.probabilities(h,2*I)
        self.assertEqual(v[-2:],(2,0))
        self.assertEqual(check.interval(h,v),(2*I,True,2*I,True))
        self.assertIn(v,dict(p))
        self.assertEqual(states.probabilities(h,2*I-1)[-2:],(2,1))
        self.assertEqual(states.probabilities(h,2*I+1)[-2:],(1,0))

    def test_random_grid(self):
        rng=Random(1849)
        for rep in range(80):
            k=2+rep%7
            h=[I]+[ref.rn(rng.randrange(1,I+1)>>rng.randrange(0,151)) for _ in range(k-1)]
            rng.shuffle(h)
            p=states.candidates(h)
            self.assertTrue(check.verify(h,p))
            L,H=check.bounds(h)
            self.assertTrue(L<=ref.total(h)<=H)
            self.assertTrue(L<=sum(h)<=H)
            for vec,d in p:
                direct=tuple(ref.rn(x*I*d.denominator,d.numerator) for x in h)
                self.assertEqual(vec,direct)
        for h in ((I,)*32,(I,1,0),(I,0,0),(I,1<<23,1<<24),(I,I,I,I)):
            self.assertTrue(check.verify(h,states.candidates(h)))
