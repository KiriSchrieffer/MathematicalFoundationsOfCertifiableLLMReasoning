"""Direct tiny-domain and rounding-cell attacks for the ordered terminal."""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
from random import Random
from unittest.mock import patch
import unittest

from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3c import arithmetic as fp
from experiments.fp_certification.phase3c.small import synthetic
from experiments.fp_certification.phase3e2.numerics import terminal as term

I=fp.ONE


def _ref_profile(w,front,axes,rivals):
    """Independent use of actual RN endpoints, including the final rounding.

    Only for differential tests. By sign-selecting each individual full dot
    the test can compare the pre-round midpoint method against exact RN.
    """
    res,s,v=front
    q=axes[-1][0]
    m=max(map(max,axes))
    table=[[s[q][i][t] for t in row] for i,row in enumerate(axes)]
    ml,mh=max(map(min,table)),max(map(max,table))
    hs=[[(ref.exp_negative(ref.rn(x-mh)),ref.exp_negative(ref.rn(x-max(ml,x)))) for x in r]
        for r in table]
    den=(max(I,ref.total([min(a for a,b in r) for r in hs])),
         ref.total([max(b for a,b in r) for r in hs]))
    values=[]
    for i,A in enumerate(axes):
        options=[]
        for token,h in zip(A,hs[i],strict=True):
            for p,D in product(h,den):
                prob=ref.rn(p*I,D)
                options.append([ref.rn(prob*t,I) for t in v[i][token]])
        values.append([(min(z),max(z)) for z in zip(*options)])
    z=[(ref.total([t[0] for t in col]),ref.total([t[1] for t in col])) for col in zip(*values)]

    def form(box,col):
        return tuple(ref.dot([pair[int((c<0)!=up)] for pair,c in zip(box,col)],col)
                     for up in (False,True))
    y=[tuple(ref.rn(zs+skip) for zs in form(z,wcol)) for wcol,skip in zip(zip(*w["O"]),res[q])]
    out={j:form(y,[row[j] for row in w["U"]]) for j in [m,*rivals]}
    l,r=out[m]
    losses=[j for j in rivals if out[j][0]>r]
    if losses:
        return -1-min(losses)
    if all(l>out[j][1] for j in rivals):
        return 0
    ties=[j for j in rivals if out[j][0]==l==r==out[j][1]]
    if ties and all(l>=out[j][1] for j in rivals):
        return 1+min(ties)
    return None


def check_actual(decision,y,target,rivals):
    if decision is None:
        return
    if decision==0:
        assert all(y[target]>y[r] for r in rivals)
    elif decision<0:
        assert -1-decision in rivals and y[-1-decision]>y[target]
    else:
        assert decision-1 in rivals and y[decision-1]==y[target]
        assert all(y[target]>=y[j] for j in rivals)


def tie_model():
    z=[[0,0],[0,0]]
    return dict(E=[[I,I>>24]]*4,P=z,Q=z,K=z,V=z,O=z,
                U=[[I,I,I,I],[0,-I,0,I]])


def sets(n):
    return [r for k in range(1,n+1) for r in combinations(range(n),k)]


def exhaustive():
    counts=Counter()
    with patch.object(ref,"exp_negative",lru_cache(None)(ref.exp_negative)):
        for V,K,d,r in ((3,2,1,1),(3,3,2,2),(3,4,3,3),(3,5,2,0),(4,3,4,2),(4,3,4,5)):
            w=synthetic(V,K,d,r)[0]
            fr=fp.front(w)
            xs={x:ref.forward(w,x) for x in product(range(V),repeat=K)}
            for x,y in xs.items():
                assert fp.forward(w,x)==y
            counts["models"]+=1
            counts["words"]+=len(xs)
            covered=set()
            alts=sets(V)
            for q in range(V):
                for pre in product(alts,repeat=K-1):
                    axes=pre+((q,),)
                    m=max(map(max,axes))
                    if max(map(min,axes))!=m:
                        continue
                    scores=[[fr[1][q][i][t] for t in row] for i,row in enumerate(axes)]
                    varies=max(map(min,scores))!=max(map(max,scores))
                    rivals=tuple(t for t in range(V) if t!=m)
                    answer=term.decide(w,fr,axes,rivals)
                    assert answer==_ref_profile(w,fr,axes,rivals)
                    counts["cells"]+=1
                    counts["varying_peak"]+=int(varies)
                    counts["resolved_varying"]+=int(varies and answer is not None)
                    single=all(len(a)==1 for a in axes)
                    counts["singletons"]+=int(single)
                    assert not single or answer is not None
                    tag="unknown" if answer is None else (
                        "positive" if answer==0 else ("lost" if answer<0 else "tie"))
                    counts[tag]+=1
                    for x in product(*axes):
                        covered.add(x)
                        check_actual(answer,xs[x],m,rivals)
                        counts["visits"]+=1
            assert covered==set(xs)
    return counts


def stress():
    rng=Random(341)
    cases=0
    for scale in (1,I):
        for e in range(254):
            unit=(1<<e)*scale
            lower=(1<<23)*unit
            high=(1<<24)*unit
            for center in (lower,lower+unit,high-unit,high):
                values={center+r for r in (-unit,-unit//2-1,-unit//2,-unit//2+1,-1,0,1,
                        unit//2-1,unit//2,unit//2+1,unit,unit+1,2*unit)}
                values=sorted(x for x in values if abs(x)<=fp.MAX*scale)
                for a,b in zip(values,values[1:]):
                    for left,right in ((a,b),(-b,-a),(b,a),(-a,-b)):
                        x,y=ref.rn(left,scale),ref.rn(right,scale)
                        assert term.compare(left,right,scale)==(x>y)-(x<y)
                        cases+=1
        for _ in range(4500):
            e=rng.randrange(277)
            a=rng.randint(-1<<e,1<<e)*scale
            b=a+rng.randint(-3,3)*scale*(1<<max(0,e-24))
            if max(abs(a),abs(b))<=fp.MAX*scale:
                x,y=ref.rn(a,scale),ref.rn(b,scale)
                assert term.compare(a,b,scale)==(x>y)-(x<y)
                cases+=1
    return cases


class TerminalTests(unittest.TestCase):
    def test_exhaustive(self):
        info=exhaustive()
        self.assertEqual(info["words"],info["singletons"])
        self.assertGreater(info["resolved_varying"],0)

    def test_midpoints(self):
        self.assertGreater(stress(),50000)
        # Tiny opposite signs can round to the same zero.
        self.assertEqual(term.compare(-I//2,I//2,I),0)
        self.assertEqual(term.compare(-I//2-1,I//2,I),-1)
        with self.assertRaises(ArithmeticError):
            term.compare(fp.MAX+1,0)

    def test_real_ties(self):
        w=tie_model()
        axes=[[0,1,2],[3]]
        front=fp.front(w)
        self.assertEqual(term.decide(w,front,axes,[0,1,2]),1)
        self.assertEqual(term.decide(w,front,axes,[1]),0)
        self.assertEqual(term.decide(w,front,axes,[2]),3)
        self.assertEqual(term.decide(w,front,axes,[]),0)
        w["U"][1][2]=2*I
        self.assertEqual(term.decide(w,fp.front(w),axes,[0,1,2]),-3)

    def test_rejections_and_no_full_output(self):
        w=tie_model()
        fr=fp.front(w)
        good=[[0,1],[3]]
        for rivals in ([3],[0,0],[1,0],[-1],[True],[4]):
            with self.assertRaises(ValueError):
                term.decide(w,fr,good,rivals)
        for axes in ([[0,1],[0]],[[0],[0,1]],[[3,3],[3]],[[4],[3]],[[0],[]]):
            with self.assertRaises(ValueError):
                term.decide(w,fr,axes,[0])
        with patch.object(fp,"forward",side_effect=AssertionError), \
             patch.object(fp,"linear",side_effect=AssertionError):
            self.assertEqual(term.decide(w,fr,good,[0,1]),1)
        with patch.object(fp,"exp_neg",side_effect=fp.Unresolved):
            self.assertIsNone(term.decide(w,fr,good,[0,1]))


if __name__=="__main__":
    print(exhaustive())
    print("midpoint pairs",stress())
