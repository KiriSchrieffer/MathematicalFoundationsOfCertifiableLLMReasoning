"""Identical binary32 computations but different joint gains under a Walsh basis."""
from fractions import Fraction as F
from itertools import product
from hashlib import sha256
from pathlib import Path
import argparse
import json
import unittest

from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3c import arithmetic as fp,checker
from experiments.fp_certification.phase3d2 import half
from experiments.fp_certification.phase3e2.numerics import gaps,gain_gate

I=fp.ONE
u=F(1,2**24)
A=1+u
eta=F(1,2**150)
axes=[[0,1],[2]]
H=[[(1 if (i&j).bit_count()%2==0 else -1)*F(1,2) for j in range(4)] for i in range(4)]


def mm(a,b):
    return [[sum(x*y for x,y in zip(row,col,strict=True)) for col in zip(*b,strict=True)] for row in a]


def diag(a):
    return [[v*int(i==j) for j in range(len(a))] for i,v in enumerate(a)]


def exact_grid(a):
    val=F(a)*I
    checker.require(val.denominator==1 and fp.rn(int(val))==val,"non-binary32 input")
    return int(val)


def model(rotated,t=48,width=8):
    V=diag([1,1,0,0])
    O=[[0,0,0,int(i==0)] for i in range(4)]
    if rotated:
        V,O=mm(V,H),mm(H,O)
    wt=dict(E=[[5,width,0,0],[6,0,0,0],[0,0,0,-F(5,2)+t*u]],P=[[0]*4,[0]*4],
            Q=diag([0]*4),K=diag([0]*4),V=V,O=O,
            U=[[0,0,int(i==3)] for i in range(4)])
    return {k:[list(map(exact_grid,r)) for r in a] for k,a in wt.items()}


def witness(rotated,t=48,width=8):
    w=model(rotated,t,width)
    ctx=gaps.Gaps(w)
    arithmetic=ctx.exact(axes,True)
    pred=gain_gate.SignalGate(w)
    bounds=pred.product(axes)
    trace=[]
    for x in product(range(3),repeat=2):
        y=ref.forward(w,x)
        checker.require(fp.forward(w,x)==y,"independent F0")
        ideal=[0,0,w["E"][x[1]][3]+(w["E"][x[0]][0]+w["E"][x[1]][0])//2]
        checker.require(y==ideal,"different logits")
        trace.append(y)
    vals=[]
    for direct,forecast in zip(arithmetic,bounds,strict=True):
        actual={k:F(direct[k],ctx.unit) for k in ("signal","penalty","F3","shared","F4","actual")}
        checker.require(forecast.separate==direct["F3"] and
                        forecast.joint_lo==direct["F4"]==forecast.joint_hi,"gate precision")
        checker.require(actual["shared"]==actual["F4"],"factor case")
        vals.append(actual)
    checker.require(vals[0]==vals[1],"equal rivals")
    e=vals[0]
    gain=e["F4"]-e["F3"]
    K=A**12-1
    mass=width if rotated else 5
    checker.require(gain==max(0,6-mass)*K,"token gain")
    # The old Phase 3C Vmax table includes every token at every position.
    Bz=A**2*eta*(11+width if rotated else 12)+(4 if rotated else 2)*A*eta
    tau=4*A**3*eta
    eps=A**5*(A**4*Bz+tau)+2*tau
    base=5-2*A*(A**5*(F(5,2)-t*u)+eps)
    checker.require(e["F3"]==base-max(6,mass)*K and e["F4"]==base-mass*K,
                    "formula disagreement")
    # Through the exact basis adjustment all four projected signs are
    # computed from frozen 3C coefficients, never from the scalar reference.
    return dict(rotated=rotated,t=t,width=str(width),weight_digest=sha256(json.dumps(w,sort_keys=True).encode()).hexdigest(),
        logits149=trace,denominator=2,token_gap=str(gain),
        legacy_ticks40={k:(v*2**40)//1 for k,v in e.items()},
        legacy_ticks80={k:(v*2**80)//1 for k,v in e.items()},
        predicted=gain_gate.decision(bounds,ctx.unit),half_ticks40=[r["weighted"] for r in half.Bound(w).prove(axes)])


class Rotation(unittest.TestCase):
    def test_orthogonal_exact(self):
        self.assertEqual(mm(H,H),diag([1]*4))
        a,b=model(False),model(True)
        self.assertEqual(mm(a["V"],a["O"]),mm(b["V"],b["O"]))
        s,t=witness(False),witness(True)
        self.assertEqual(s["logits149"],t["logits149"])
        self.assertEqual(s["predicted"],"joint_only")
        self.assertEqual(t["predicted"],"neither")
        self.assertLess(s["legacy_ticks40"]["F3"],0)
        self.assertGreater(s["legacy_ticks40"]["F4"],0)
        self.assertLess(t["legacy_ticks40"]["F4"],0)

    def test_fixed_function_multiple_biases(self):
        for t in range(32,81,4):
            a,b=witness(False,t),witness(True,t)
            self.assertEqual(a["logits149"],b["logits149"])

    def test_same_function_varying_hidden_component(self):
        ref_logits=witness(False)["logits149"]
        for i in range(20,33):
            width=F(i,4)
            for rotate in (False,True):
                a=witness(rotate,width=width)
                self.assertEqual(a["logits149"],ref_logits)
                if rotate and i==22:
                    self.assertTrue(a["legacy_ticks80"]["F4"]>0)
                    self.assertEqual(a["legacy_ticks40"]["F4"],0)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    files=[Path(__file__),*(Path(m.__file__) for m in (fp,ref,checker,half,gaps,gain_gate))]
    report=dict(digests={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                examples=[witness(False),witness(True)],
                family=[witness(True,width=F(i,4)) for i in range(20,33)])
    location=Path(__file__).resolve().parent/"results"/"rotation.json"
    if args.write:
        with location.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2)
    else:
        checker.require(json.loads(location.read_bytes())==report,"changed witness")
    print([(r["predicted"],r["legacy_ticks40"],r["half_ticks40"]) for r in report["examples"]])
