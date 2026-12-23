"""Three exact separations inside the frozen binary32 graph, without training."""
from fractions import Fraction as F
import unittest

from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3c import arithmetic as fp
from experiments.fp_certification.phase3d2.half import Bound
from experiments.fp_certification.phase3e2.numerics.gaps import Gaps

I=fp.ONE
u=F(1,2**24)
A=1+u
eta=F(1,2**150)
tau=2*A*eta
axes=[[0,1],[2]]
names=("F3","shared","F4","actual")


def grid(v):
    num=F(v)*I
    if num.denominator!=1 or fp.rn(int(num))!=num:
        raise ArithmeticError("not exactly representable")
    return int(num)


def model(E,V,O,U):
    w=dict(E=E,P=[[0,0],[0,0]],Q=[[0,0],[0,0]],K=[[0,0],[0,0]],V=V,O=O,U=U)
    return {k:[list(map(grid,row)) for row in mat] for k,mat in w.items()}


def negative(t,n):
    o=F(n,2**25)
    w=model([[5,0],[t,0],[0,1]],[[0,-1],[0,0]],[[0,0],[0,o]],[[0,0,0],[1,1,0]])
    bz=2*t*A**2*eta+tau
    by=A**2*bz*o+tau
    eps=A**3*by+2*tau
    c=A**3-1+eps
    f3=5*o-(A**8-1)*t*o-2*A*(1+c)
    f4=(2-A**8)*5*o-2*A*(1+c)
    actual=(2-A**8)*5*o-2*(1+c)
    return w,(f3,f4,f4,actual)


def positive(r=58,b=64):
    t=2-12*u
    o=1-6*u
    z=r*u**2
    w=model([[1,0],[1,1],[0,1]],[[-t,-1],[0,0]],[[0,o],[0,z]],[[0,0,0],[0,0,b]])
    bz1,bz2=2*t*A**2*eta+tau,2*A**2*eta+tau
    by=A**2*(bz1*o+bz2*z)+tau
    c=b*(A**3-1+A**3*by)+2*tau
    beta=b*(t*o+z)*A**8
    f3=2*(b*(1-u)-c*A)-beta
    f4=2*(b-c)*(1-u)-beta
    actual=2*(b-c)-beta
    return w,(f3,f3,f4,actual)


class NetworkSeparations(unittest.TestCase):
    def compare(self,w,expected):
        ctx=Gaps(w)
        self.assertEqual(Bound(w).envelope(axes)["h"],[[I,I],[I]])
        for i in (0,1):
            raw=fp.forward(w,[i,2])
            self.assertEqual(raw,ref.forward(w,[i,2]))
            self.assertGreater(raw[2],max(raw[:2]))
        for row in ctx.exact(axes,True):
            self.assertEqual(tuple(F(row[k],ctx.unit) for k in names),expected)
        self.assertTrue(all(e["weighted"]>0 for e in Bound(w).prove(axes)))
        return tuple(int((x*2**40)//1) for x in expected)

    def test_actual_denominator(self):
        for t in (F(6),F(49,8),F(13,2),F(7)):
            w,expected=negative(t,13421782)
            f3,s,f4,D=self.compare(w,expected)
            self.assertTrue(f3<s==f4<0<D)

    def test_token_coupling(self):
        for t in (F(6),F(49,8),F(13,2),F(7)):
            w,expected=negative(t,13421783)
            f3,s,f4,D=self.compare(w,expected)
            self.assertTrue(f3<0<s==f4<D)

    def test_shared_factor_even_with_equal_options(self):
        w,expected=positive()
        self.assertEqual(self.compare(w,expected),(-2,-2,1,8388607))
        for r in (56,57,58,59,60):
            for b in (128,256):
                f3,s,f4,D=self.compare(*positive(r,b))
                self.assertTrue(f3==s<0<f4<D)


if __name__=="__main__":
    unittest.main()
