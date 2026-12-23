from copy import deepcopy
from itertools import product,combinations
from random import Random
import unittest

from experiments.fp_certification.phase3c import arithmetic as fp
from experiments.fp_certification.preflight import total
from experiments.fp_certification.phase3e2.numerics import path_precision as pp,check_path


def walks(n,edges,mode):
    adj=[[] for _ in range(n)]
    for a,b,w in edges:
        adj[a].append((b,w))

    def explore(v,vals):
        if v==n-1:
            if mode=="final":
                yield sum(vals)
            if mode=="prefix":
                for i in range(len(vals)+1):
                    yield sum(vals[:i])
            if mode=="ordered":
                for i in range(len(vals)+1):
                    for j in range(i,len(vals)+1):
                        yield sum(vals[i:j])
            if mode=="any":
                for included in product((0,1),repeat=len(vals)):
                    yield sum(w*keep for w,keep in zip(vals,included,strict=True))
            return
        for dest,x in adj[v]:
            yield from explore(dest,vals+[x])
    yield from explore(0,[])


def oracle(values):
    def significant(x):
        return len(bin(abs(x))[2:].rstrip("0"))
    return dict(max_bits=max(significant(v) for v in values),
                max_abs=max(map(abs,values)),exact=all(abs(v)<=fp.MAX and fp.rn(v)==v for v in values))


def report(seed=31151,graphs=280,products=140):
    random=Random(seed)
    I=fp.ONE
    values=[0,1,-1,2**23-1,2**23,I,-I,3*I//2,-I//2,3*I//2**24,-I//2**24,
            fp.MAX,-fp.MAX,fp.MAX//2,-fp.MAX//2]
    counts=dict(graphs=0,cartesian=0,sums=0,certificates=0,accepted=0)
    def audit(n,edges,mode):
        allvals=list(walks(n,edges,mode))
        truth=oracle(allvals)
        proof=pp.certify(n,edges,mode)
        if not check_path.verify(n,edges,mode,proof):
            raise ValueError("invalid potential")
        candidate={k:proof[k] for k in truth}
        if truth!=candidate:
            raise ValueError((truth,candidate,n,mode,edges))
        counts["certificates"]+=1
        counts["sums"]+=len(allvals)
        counts["accepted"]+=int(proof["exact"])
        return candidate
    for rep in range(graphs):
        n=random.randrange(2,9)
        edges=[(0,n-1,random.choice(values))]
        for a,b in combinations(range(n),2):
            for _ in range(random.choice((0,0,1,1,1,2))):
                edges.append((a,b,random.choice(values)))
        random.shuffle(edges)
        for mode in pp.MODES:
            audit(n,edges,mode)
        counts["graphs"]+=1
    for rep in range(products):
        n=random.randrange(2,8)
        rows=[[abs(random.choice(values)) for _ in range(random.randint(1,3))] for i in range(n-1)]
        edges=[(i,i+1,x) for i,axis in enumerate(rows) for x in axis]
        widths=pp.all_widths(rows)
        for mode,bits in zip(pp.MODES,widths,strict=True):
            candidate=audit(n,edges,mode)
            if pp.cartesian(rows,mode)!=candidate or bits!=candidate["max_bits"]:
                raise ArithmeticError((candidate,rows,mode,bits))
        counts["cartesian"]+=1
    return counts


class PathPrecisionTests(unittest.TestCase):
    def test_families(self):
        self.assertEqual(report()["certificates"],1680)

    def test_counterexamples(self):
        I=fp.ONE
        u=I>>24
        cases=[([I,u,u],(24,25,25,25)),([u,u,I],(24,24,25,25)),
               ([I//2,u,u,I//2],(24,24,24,25))]
        for row,expected in cases:
            self.assertEqual(pp.all_widths([[a] for a in row]),expected)
        self.assertEqual(total([I,u,-u]),I-u)
        self.assertEqual(total([I,u,u]),I)
        self.assertEqual(fp.rn(I+u),I)

    def test_inexact_prefix_even_when_final_float_exact(self):
        I=fp.ONE
        u=I>>24
        row=[I,u,3*u]
        self.assertEqual(total(row),sum(row))
        self.assertFalse(pp.cartesian([[x] for x in row])["exact"])

    def test_all_negative_needs_both_directions(self):
        I=fp.ONE
        u=I>>24
        edges=[(0,1,-I),(0,1,-I//2),(1,2,-2*u),(1,2,-3*u)]
        cert=pp.certify(3,edges,"final")
        p=cert["max"]
        self.assertTrue(all(fp.rn(z)==z for a,b,w in edges
                            for z in [p["start"][a]+w+p["stop"][b]]))
        self.assertFalse(cert["exact"])
        self.assertEqual(cert["max_bits"],25)

    def test_overflow_separate(self):
        row=[[fp.MAX],[fp.MAX]]
        cert=pp.cartesian(row)
        self.assertEqual(cert["max_bits"],24)
        self.assertFalse(cert["exact"])

    def test_adversarial(self):
        edges=[(0,2,1),(0,1,fp.ONE),(1,2,fp.ONE)]
        cert=pp.certify(3,edges,"ordered")
        self.assertTrue(check_path.verify(3,edges,"ordered",cert))
        for key,value in (("max_bits",2),("exact",False),("range_witness",[]),
                          ("bit_witness",[0]),("mode","prefix")):
            bad=deepcopy(cert)
            bad[key]=value
            with self.assertRaises(ValueError):
                check_path.verify(3,edges,"ordered",bad)
        bad=deepcopy(cert)
        bad["max"]["start"][1]+=1
        with self.assertRaises(ValueError):
            check_path.verify(3,edges,"ordered",bad)
        for example in [[(1,0,0)],[(0,1,fp.MAX+1)],[(0,1,fp.ONE+1)],[]]:
            with self.assertRaises(ValueError):
                pp.certify(2,example)


if __name__=="__main__":
    print(report())
    unittest.main()
