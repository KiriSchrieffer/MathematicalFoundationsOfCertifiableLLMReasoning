"""Tiny exact tables and an explicitly executed two-head binary32 network."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import prod
from random import Random
import unittest

from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3c import arithmetic as fp
from experiments.fp_certification.phase3e2.numerics import dual,multihead as mh,multihead_check

I=fp.ONE


def two_heads(t):
    """Exact scalar implementation of a toy K=2, two 1-d heads, shared residual."""
    E=((-128*I,0),(0,-2*I),(0,I))
    rows=(E[t],E[2])
    q=ref.dot(rows[1],(0,I))
    keys=[ref.dot(x,(I,0)) for x in rows]
    scores=[ref.rn(q*k,I) for k in keys]
    weights=[ref.exp_negative(ref.rn(s-max(scores))) for s in scores]
    den=ref.total(weights)
    probabilities=[ref.rn(a*I,den) for a in weights]
    values=[[ref.dot(x,(0,s*I)) for x in rows] for s in (1,-1)]
    attn=[ref.dot(probabilities,tok) for tok in values]
    y=ref.add(rows[1],ref.linear(attn,[[0,4*I],[0,4*I]]))
    logits=ref.linear(y,[[0,0,0],[0,0,I//4]])
    return weights,den,values,attn,logits


def example():
    tables=[two_heads(t) for t in (0,1)]
    axis=[]
    for h,d,v,z,y in tables:
        axis.append(mh.Item(0,(F(h[0],I),)*2,tuple(F(row[0],I) for row in v)))
    final=mh.Item(0,(1,1),(1,-1))
    return mh.Instance(F(1,4),(tuple(axis),(final,)),((1,2),)*2,(((1,1),(1,1)),)*2)


def brute(c,lam):
    """Enumerate complete paths, all d corners, and independent rho corners."""
    H=len(c.den)
    best=None
    for d in product((0,1),repeat=H):
        vals=[F(pair[t]) for pair,t in zip(c.den,d)]
        prices=[]
        for j in range(H):
            key=d[:j]+d[j+1:]
            i=j if c.mode=="constant" else j*2**len(key)+int("".join(map(str,key)) or "0",2)
            prices.append(lam[i])
        for opts in product(*c.axes):
            core=c.fixed+sum(t.c for t in opts)+sum(
                sum(t.h[j]*t.b[j] for t in opts)/vals[j] for j in range(H))
            for rays in product((0,1),repeat=H*len(opts)):
                cost=core*prod(vals)+sum(prices[j]*(sum(
                     t.h[j]*c.rho[i][j][rays[i*H+j]] for i,t in enumerate(opts))-vals[j])
                                 for j in range(H))
                if best is None or cost<best:
                    best=cost
    return best


class MultipleDenominators(unittest.TestCase):
    def test_toy(self):
        for t in (0,1):
            h,d,v,z,y=two_heads(t)
            self.assertEqual(h,[t*I,I])
            self.assertEqual(d,(1+t)*I)
            self.assertEqual(z,[-I//2,I//2] if t else [I,-I])
            self.assertEqual(y,[0,0,I//4])
            self.assertEqual(d,fp.rn(h[0]+h[1]))
        c=example()
        for mode,val,lam in (("constant",F(-1,2),(0,0)),("cross",F(1,4),(-1,1,1,-1))):
            m=replace(c,mode=mode)
            cert=mh.solve(m)
            self.assertEqual(cert.value,val)
            self.assertTrue(multihead_check.check(m,cert))
            self.assertEqual(brute(m,lam),val)

    def test_random_tables(self):
        rng=Random(2017)
        for case in range(36):
            H=1+case%2
            A=tuple(tuple(mh.Item(rng.randint(-3,3),tuple(rng.randint(1,5) for _ in range(H)),
                                 tuple(rng.randint(-4,4) for _ in range(H))) for _ in range(2))
                    for i in range(2))
            den=tuple((sum(min(t.h[j] for t in row) for row in A),
                       sum(max(t.h[j] for t in row) for row in A)) for j in range(H))
            rho=tuple(tuple((F(7,8),F(9,8)) if case%3 else (F(1),F(1)) for _ in range(H)) for row in A)
            c=mh.Instance(rng.randint(-4,4),A,den,rho)
            full=replace(c,mode="cross")
            order=[]
            for m in (c,full):
                cert=mh.solve(m)
                self.assertTrue(multihead_check.check(m,cert))
                self.assertEqual(cert.value,brute(m,cert.multiplier))
                if H==1:
                    terms=[[(a.h[0],a.b[0],a.c) for a in row] for row in A]
                    faces=[tuple(int(v*8) for v in e[0]) for e in rho]
                    one=dual.solve(terms,m.fixed,*den[0],faces,8)
                    self.assertEqual(cert.value,one.value)
                order.append(cert.value)
            self.assertLessEqual(*order)
            # Exact unrounded denominators are feasible for this table family.
            for path in product(*A):
                d=[sum(t.h[j] for t in path) for j in range(H)]
                true=prod(d)*(c.fixed+sum(t.c for t in path)+sum(F(sum(t.h[j]*t.b[j]
                    for t in path),d[j]) for j in range(H)))
                self.assertLessEqual(order[1],true)

    def test_three_heads(self):
        c=mh.Instance(1,((mh.Item(0,(1,2,3),(1,-5,3)),mh.Item(-1,(4,3,3),(1,5,3))),),
                      ((1,4),(2,3),(3,3)),(((1,1),)*3,),"cross")
        cert=mh.solve(c)
        self.assertTrue(multihead_check.check(c,cert))
        self.assertEqual(cert.value,brute(c,cert.multiplier))

    def test_bad(self):
        c=example()
        cert=mh.solve(c)
        for proof in (replace(cert,value=cert.value+1),replace(cert,value=cert.value-1),
                      replace(cert,multiplier=(0,)),replace(cert,support=cert.support[:1]),
                      replace(cert,multiplier=(0.0,0))):
            with self.assertRaises(ValueError):
                multihead_check.check(c,proof)
        with self.assertRaises(ArithmeticError):
            mh.solve(c,max_steps=0)


if __name__=="__main__":
    unittest.main()
