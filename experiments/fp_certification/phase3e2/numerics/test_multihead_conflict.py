"""A binary32 graph with exact paired cancellation and nonlinear numerator.

This graph is a mathematical construction. No trained or new panel data enter.
"""
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import argparse
import json
import unittest

from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3c import arithmetic as fp
from experiments.fp_certification.phase3e2.numerics import multihead as mh,multihead_check as mc
from experiments.fp_certification.phase3e2.numerics import test_multihead as linear

I=ref.ONE


def graph(t):
    E=((-128*I,0),(-11629080*(I>>24),-4*I),(0,0),(0,I))
    x=[E[t],E[3]]
    scores=[ref.rn(ref.dot(x[-1],(0,I))*ref.dot(r,(I,0)),I) for r in x]
    weights=[ref.exp_negative(ref.rn(y-max(scores))) for y in scores]
    if weights!=[fp.exp_neg(fp.rn(s-max(scores))) for s in scores]:
        raise ArithmeticError("score failure")
    den=ref.total(weights)
    p=[ref.rn(h*I,den) for h in weights]
    v=[[ref.dot(a,(0,b*I)) for a in x] for b in (1,-1)]
    z=[ref.dot(p,c) for c in v]
    O=[[0,8*I],[0,8*I]]
    U=[[0,0,0,0],[0,0,0,I//8]]
    y=ref.add(x[-1],ref.linear(z,O))
    logits=ref.linear(y,U)
    return weights,den,v,z,logits


def nonlinear():
    opts=[]
    for t in range(3):
        h,d,v,z,y=graph(t)
        if not (h==[t*I//2,I] and d==I+t*I//2 and z[0]==-z[1] and y==[0,0,0,I//8]):
            raise ArithmeticError("incorrect toy execution")
        opts.append(mh.Item(0,(F(t,2),)*2,tuple(F(b[0],I) for b in v)))
    return mh.Instance(F(1,8),(tuple(opts),(mh.Item(0,(1,1),(1,-1)),)),
                       ((1,2),)*2,(((1,1),(1,1)),)*2)


def proof(instance):
    cert=mh.solve(instance)
    mc.check(instance,cert)
    if linear.brute(instance,cert.multiplier)!=cert.value:
        raise ArithmeticError("corner mismatch")
    return dict(weighted_value=str(cert.value),prices=list(map(str,cert.multiplier)),
                support=[dict(probability=str(w),options=list(p.options),denominator=list(p.corner),
                           ends=list(p.ends)) for w,p in cert.support],pivots=cert.iterations)


def result():
    cases=[]
    for model,xs,toy,source in ((linear.example(),range(2),"affine",linear.two_heads),
                                 (nonlinear(),range(3),"nonlinear",graph)):
        raw=[source(t) for t in xs]
        cases.append(dict(graph=toy,grid=str(I),traces=raw,constant=proof(model),
                          cross=proof(replace(model,mode="cross"))))
    paths=[Path(__file__),*(Path(m.__file__) for m in (mh,mc,linear,ref,fp))]
    return dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in paths},
                order=("h","denominator","values","head_outputs","logits"),
                comments="Synthetic frozen-operation examples, outside the single-head historical panel.",
                cases=cases)


class NonlinearCancellation(unittest.TestCase):
    def test_conflict(self):
        c=nonlinear()
        self.assertEqual(proof(c)["weighted_value"],"-3/4")
        self.assertEqual(proof(replace(c,mode="cross"))["weighted_value"],"-19/48")

    def test_affine(self):
        c=linear.example()
        self.assertEqual(proof(c)["weighted_value"],"-1/2")
        self.assertEqual(proof(replace(c,mode="cross"))["weighted_value"],"1/4")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    packet=json.loads(json.dumps(result()))
    path=Path(__file__).resolve().parent/"results"/"multihead.json"
    if args.write:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(packet,f,indent=2)
    elif json.loads(path.read_bytes())!=packet:
        raise ArithmeticError("changed archive")
    print([(r["graph"],r["constant"]["weighted_value"],r["cross"]["weighted_value"])
           for r in packet["cases"]])
