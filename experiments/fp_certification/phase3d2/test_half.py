"""Differential tests against the Phase 3A integer/Taylor reference.

All comparisons are exact, including the weighted lower bounds. The test
enumerates complete tiny domains; the certifier itself never needs to do so.
"""
from functools import lru_cache
from itertools import product
from math import prod
from unittest.mock import patch
import unittest

from experiments.fp_certification import preflight as ref
from experiments.fp_certification.phase3c.small import synthetic
from experiments.fp_certification.phase3d2 import cells, half


I = ref.ONE
Q = 1 << 40


def inner(a,b):
    return sum(x*y for x,y in zip(a,b, strict=True))


def trace(w,x):
    rows = [ref.add(w["E"][t],pos) for t,pos in zip(x,w["P"],strict=True)]
    q = ref.linear(rows[-1],w["Q"])
    scale = ref.sqrt_int(len(q))
    scores = [ref.rn(ref.dot(q,ref.linear(r,w["K"]))*I,scale) for r in rows]
    maximum = max(scores)
    h = [ref.exp_negative(ref.rn(s-maximum)) for s in scores]
    den = ref.total(h)
    values = [ref.linear(r,w["V"]) for r in rows]
    products = [[ref.rn(ref.rn(e*I,den)*v,I) for v in row]
                for e,row in zip(h,values,strict=True)]
    z = [ref.total(col) for col in zip(*products,strict=True)]
    y = ref.add(rows[-1],ref.linear(z,w["O"]))
    logits = ref.forward(w,x)
    if ref.linear(y,w["U"]) != logits:
        raise ArithmeticError("reference trace mismatch")
    return maximum,h,den,values,products,z,y,logits


def all_cells(bound):
    """Partition by the first label occurrence (if necessary), then first pivot."""
    k = bound.k
    for q in range(len(bound.U)):
        for m in range(q,len(bound.U)):
            for anchor in ([None] if m==q else range(k-1)):
                prefix = [[m] if i==anchor else list(range(m+int(anchor is None or i>anchor)))
                          for i in range(k-1)]
                for axes,_ in cells.pivots(prefix+[[q]],bound.s[q]):
                    yield axes


def relaxed_enumeration(w, info, axes, rival):
    """Minimize all three relaxed objectives over whole tuples and shared
    endpoint chains. This does not use Bound.ends or factor the minima."""
    m = info["m"]
    columns = list(zip(*w["U"], strict=True))
    delta = [a-b for a,b in zip(columns[m],columns[rival],strict=True)]
    vec = [inner(row,delta) for row in w["O"]]
    path = list(map(abs,vec))
    r = ref.add(w["E"][info["q"]], w["P"][-1])
    readout = sum(half.output_loss(info["y"],columns[j]) for j in (m,rival))
    fixed = inner(path,info["rz"]) + inner(info["ry"],map(abs,delta))*I + readout*I**2
    signal = inner(r,delta)*I**2 - fixed
    opts = []
    for i, axis in enumerate(axes):
        terms = []
        for idx,t in enumerate(axis):
            v = ref.linear(ref.add(w["E"][t],w["P"][i]), w["V"])
            terms.append((info["h"][i][idx],inner(v,vec)*I,inner(info["terms"][i][idx],path)))
        opts.append(terms)
    uniform_error = sum(max(p for h,b,p in row) for row in opts)
    unit = 1<<24
    factor = unit**(len(axes)-1)
    candidates = []
    for choices in product(*opts):
        hs,bs,errors = zip(*choices,strict=True)
        weighted = inner(hs,bs)*factor
        for base in (unit-1,unit+1):
            den = hs[0]
            for i,h in enumerate(hs[1:]):
                den = (den + h*unit**i)*base
            for d in (info["dmin"],info["dmax"]):
                candidates.append((weighted+den*(signal-uniform_error),
                    weighted+den*signal-info["dmax"]*sum(errors)*factor,
                    weighted+d*factor*(signal-uniform_error)))
    raw = [min(column) for column in zip(*candidates, strict=True)]
    tick = factor*I**5
    best = max(raw)
    return dict(rival=rival, uniform=raw[0]*Q//tick,coupled=raw[1]*Q//tick,
                ranged=raw[2]*Q//tick,weighted=best*Q//tick,
                lower=min(best*Q*I//(tick*d) for d in (info["dmin"],info["dmax"])))


class HalfTests(unittest.TestCase):
    def check_cell(self, w, bound, axes):
        info = bound.envelope(axes)
        cert = bound.prove(axes)
        rivals = [j for j in range(len(w["E"])) if j!=info["m"]]
        self.assertEqual([c["rival"] for c in cert],rivals)
        self.assertEqual(bound.prove(axes,[rivals[-1]]),[cert[-1]])
        outcomes = []
        for x in product(*axes):
            M,h,d,vs,products,z,y,logits = trace(w,x)
            self.assertEqual((M,x[-1],max(x)),(info["M"],info["q"],info["m"]))
            chosen = [axes[i].index(t) for i,t in enumerate(x)]
            for i,idx in enumerate(chosen):
                self.assertEqual(info["h"][i][idx],h[i])
                self.assertEqual(vs[i],bound.v[i][x[i]])
                for a,p in enumerate(products[i]):
                    # Error versus the mathematical product (h_i / D)*v,
                    # including both division and multiplication roundings.
                    self.assertLessEqual(abs(p*d-h[i]*vs[i][a])*I,info["terms"][i][idx][a]*d)
            for a,v in enumerate(z):
                lo,hi = info["z"][a]
                self.assertTrue(lo<=v<=hi)
                self.assertLessEqual(abs(v-sum(t[a] for t in products))*I,info["rz"][a])
            for a,v in enumerate(y):
                lo,hi = info["y"][a]
                self.assertTrue(lo<=v<=hi)
                self.assertLessEqual(abs((v-bound.r[x[-1]][a])*I-inner(z,bound.O[a])),
                                     info["ry"][a])
            for v,col in zip(logits,bound.U,strict=True):
                self.assertLessEqual(abs(v*I-inner(y,col)),half.output_loss(info["y"],col))
            for c in cert:
                gap = logits[max(x)]-logits[c["rival"]]
                for key in ("uniform","coupled","ranged","weighted"):
                    self.assertLessEqual(c[key]*I*I,gap*d*Q)
                self.assertLessEqual(c["lower"]*I,gap*Q)
            outcomes.append((d,logits))
        self.assertEqual((min(d for d,_ in outcomes),max(d for d,_ in outcomes)),
                         (info["dmin"],info["dmax"]))
        for c in cert:
            self.assertEqual(c["weighted"],max(c[k] for k in ("uniform","coupled","ranged")))
            if len(w["E"]) <= 5:
                self.assertEqual(c,relaxed_enumeration(w,info,axes,c["rival"]))
        if all(c["weighted"]>0 for c in cert):
            for _,logits in outcomes:
                self.assertTrue(all(logits[info["m"]]>logits[j] for j in rivals))
        return outcomes,cert

    def test_complete_tiny_domains(self):
        nontrivial = varying = exceeded = negative = 0
        with patch.object(ref,"exp_negative",lru_cache(None)(ref.exp_negative)):
            for v,k,d in ((3,2,1),(3,3,4),(3,4,3),(4,3,4),(5,3,2)):
                for rep in range(3):
                    w,_ = synthetic(v,k,d,rep)
                    bound = half.Bound(w)
                    seen = set()
                    for axes in all_cells(bound):
                        values,proof = self.check_cell(w,bound,axes)
                        nontrivial += len(values)>1
                        varying += len({d0 for d0,_ in values})>1
                        exceeded += len(values)>1 and all(c["weighted"]>0 for c in proof)
                        negative += any(c["weighted"]<0 for c in proof)
                        for x in product(*axes):
                            self.assertNotIn(x,seen)
                            seen.add(x)
                    self.assertEqual(len(seen),v**k)
        self.assertTrue(min(nontrivial,varying,exceeded,negative)>0)

    def test_subnormal_and_tied_logits(self):
        for scale in (103,150):
            w = dict(E=[[0],[I],[I]],P=[[0],[0],[0]],Q=[[I]],K=[[scale*I]],
                     V=[[3]],O=[[I]],U=[[I,I,I]])
            bound = half.Bound(w)
            axes = [[0,1],[0,1],[2]]
            outcomes,cert = self.check_cell(w,bound,axes)
            info = bound.envelope(axes)
            self.assertEqual(info["h"][0],[1 if scale==103 else 0,I])
            self.assertEqual((info["dmin"],info["dmax"]),(I,3*I))
            self.assertTrue(all(len(set(y))==1 for _,y in outcomes))
            self.assertTrue(all(c["weighted"]<=0 and c["lower"]<=0 for c in cert))
            self.assertEqual(half.add_range(-3,-2,1,4),(-2,2,0))

    def test_signed_rounding_and_range_guards(self):
        self.assertEqual(half.half(0),0)
        self.assertEqual(half.half(1),1<<148)
        self.assertEqual(half.half(I*I-1),1<<273)
        self.assertEqual(half.half(I*I),1<<274)
        for invalid in (-1,ref.MAX*I+1):
            with self.assertRaises(ArithmeticError):
                half.half(invalid)
        for weight,value in product((0,1,3,I//2,I),(-I,-3,0,3,I)):
            lo,hi,loss = half.product_loss(weight,value,I,3*I)
            for den in (I,2*I,3*I):
                p = ref.rn(ref.rn(weight*I,den)*value,I)
                self.assertTrue(lo<=p<=hi)
                self.assertLessEqual(abs(p*den-weight*value)*I,loss*den)

    def test_reject_bad_cell_or_rivals(self):
        w = dict(E=[[I],[2*I],[0]],P=[[0],[0]],Q=[[I]],K=[[I]],
                 V=[[I]],O=[[I]],U=[[0,0,I]])
        b = half.Bound(w)
        for axes in ([[0],[2,1]], [[2]], [[],[2]], [[0,0],[2]], [[-1],[2]],
                     [[1,2],[0]], [[True],[2]], [[0,3],[2]]):
            with self.assertRaises(ValueError):
                b.envelope(axes)
        # Even with a common target the score maximum must be fixed.
        w["E"] = [[I],[2*I],[-I]]
        w["K"] = [[-I]]
        b = half.Bound(w)
        with self.assertRaises(ValueError):
            b.envelope([[0,1],[2]])
        for rivals in ([],[2],[-1],[3],[0,0],[True]):
            with self.assertRaises(ValueError):
                b.prove([[0],[2]],rivals)

    def test_development_boundary_non_singletons(self):
        w = ref.read_weights(123,ref.read_base(123))
        bound = half.Bound(w)
        count = 0
        for axes in ([[22],list(range(23)),[23],[20]], [list(range(22)),[22],[23],[20]]):
            self.check_cell(w,bound,axes)
            count += prod(map(len,axes))
        self.assertEqual(count,45)
