"""Small-domain geometry, statistical checks, frozen schema and failure handling."""
import ast
from copy import deepcopy
from itertools import combinations,product
import json
import math
from pathlib import Path
import unittest
import numpy as np
from experiments.fp_certification.phase3e2.heterogeneity import model
from experiments.fp_certification.phase3e2.heterogeneity import features as feat
from experiments.fp_certification.phase3e2.heterogeneity.statistics import holm,sign_p,ranks,labels
from experiments.fp_certification.phase3e2.heterogeneity.replay import locked,independent
from experiments.fp_certification.phase3e2.heterogeneity.archive import rows
from experiments.fp_certification.phase3e2.heterogeneity.extract import weights
from experiments.fp_certification.phase3e2.pipeline import signature


def direct(x,y,h):
    matrix=[[a+b for b in y] for a in x]
    def dp(a,b,d):
        values=[matrix[i][j] for i in a for j in b]
        if min(values)>0:return 0
        if not d or len(values)==1:return len(values)
        candidates=[]
        for axis,indices,v in ((0,a,x),(1,b,y)):
            if len(indices)<=1:continue
            seq=sorted(indices,key=lambda i:(v[i],i))
            bad=sum(min(values)+v[i]-v[seq[0]]<=0 for i in seq)
            key=((len(seq)-bad)/len(seq),v[seq[-1]]-v[seq[0]],len(seq),-axis)
            candidates.append((key,axis,seq,bad if bad<len(seq) else len(seq)//2))
        _,axis,seq,n=max(candidates)
        return sum(dp(a,sub,d-1) if axis else dp(sub,b,d-1)
                   for sub in (seq[:n],seq[n:]))
    return dp(list(range(len(x))),list(range(len(y))),h)


class Geometry(unittest.TestCase):
    def test_rank_counts_and_thresholds(self):
        cols=[p for n in range(1,4) for p in product((-1,0,1),repeat=n)]
        for a,b in product(cols,repeat=2):
            self.assertEqual(feat.count(np.array(a),np.array(b)),sum(x+y<=0 for x,y in product(a,b)))
            for d in range(5):
                self.assertEqual(direct(a,b,d),feat.signal_loss(a,b,d))

    def test_disjoint_positions(self):
        for v in range(2,8):
            expected=set(product(range(v),repeat=4))
            for m in range(v):
                for q in range(m+1):
                    for t in (range(m+1) if q==m else (m,)):
                        for i in range(3):
                            groups=[(t,) if j==i else range(t+int(j>i)) for j in range(3)]
                            for prefix in product(*groups):
                                x=prefix+(q,)
                                self.assertEqual(m,max(x))
                                expected.remove(x)
            self.assertFalse(expected)

    def test_local_size_limits(self):
        for bound,d in ((3,11),(4,15),(16,63)):
            for t in range(d+1):
                pending=[(t+1,t+1,0),(max(t,1),t+1,0),(max(t,1),max(t,1),0)]
                while pending:
                    a,b,steps=pending.pop()
                    if steps==4:
                        self.assertLessEqual(max(a,b),bound)
                    elif a*b>4:
                        s,k=min(a,b),max(a,b)
                        pending.extend(((s,k//2,steps+1),(s,k-k//2,steps+1)))

    def test_both_cutoffs_sharp(self):
        x=np.array([0,0,1,2]+[10]*9)
        y=np.array([-5,-5,-1,0]+[10]*9)
        self.assertEqual(feat.mixing(x,y,13),(3,0,1,1))
        x=np.ones(17)
        x[4]=-1
        self.assertEqual(feat.mixing(x,np.zeros(17),17),(68,3,0,4))


class Forecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        locked()
        cls.inputs=[]
        for r in rows()[:3]:
            w=weights(r)
            p=model.predict(w)
            if p["weights"]!=signature(w):raise AssertionError("model")
            cls.inputs.append(dict(prediction=p,weight_sha256=p["weights"],frontier=int(r["strict"]),
                     **{k:int(r[k]) for k in ("strict","middle_H","signal_H","signal_F4","low","prior")}))
        cls.weights=w

    def test_deterministic(self):
        w=dict(reversed(list(self.weights.items())))
        snapshot=model.digest(w)
        self.assertEqual(model.predict(w),self.inputs[-1]["prediction"])
        self.assertEqual(model.digest(w),snapshot)
        with self.assertRaises(ValueError):model.predict(dict(w,seed=5))
        with self.assertRaises(ValueError):model.predict(dict(w,prior=1000))
        with self.assertRaises(ValueError):model.predict(dict(w,low=[]))
        w=deepcopy(w)
        w["K"][0][0]+=1
        with self.assertRaises(ValueError):model.predict(w)

    def test_independent_score(self):
        replay=json.loads(json.dumps(self.inputs))
        report=model.evaluate(replay)
        independent(replay,report)
        self.assertFalse(report["minimum_cohort_met"])
        self.assertTrue(all(not report["targets"][t]["clears_rule"] for t in model.TARGETS[:3]))
        with self.assertRaises(ValueError):model.evaluate(replay+replay)
        with self.assertRaises(ValueError):model.evaluate([])
        for change in ("bad_key","negative","edit"):
            bad=deepcopy(replay)
            if change=="bad_key":bad[0]["weight_sha256"]="x"*64
            elif change=="negative":bad[0]["signal_H"]=-1
            else:bad[0]["prediction"]["estimates"]["H"]+=1
            with self.assertRaises(ValueError):model.evaluate(bad)

    def test_signed_decline_retained(self):
        r=dict(self.inputs[2])
        r["middle_H"]=r["strict"]
        r["frontier"]=r["prior"]
        out,_=labels(r)
        self.assertLess(out["split"],0)
        self.assertLess(out["frontier"],0)

    def test_route_imports(self):
        src=Path(feat.__file__).read_text(encoding="utf8")
        tree=ast.parse(src)
        imports={q.name for x in ast.walk(tree) if isinstance(x,ast.Import) for q in x.names}
        self.assertEqual(imports,{"math","numpy"})
        extra={(x.module,name.name) for x in ast.walk(tree) if isinstance(x,ast.ImportFrom)
               for name in x.names}
        self.assertEqual(extra,{("bisect","bisect_right")})
        names={x.id for x in ast.walk(tree) if isinstance(x,ast.Name)}
        self.assertFalse(names & {"open","eval","exec","getattr","seed","cohort","strict","read","prior"})

    def test_sign_and_holm(self):
        for n in range(10):
            for w in range(n+1):
                direct=sum(sum(t)>=w for t in product((0,1),repeat=n))/(1<<n)
                self.assertEqual(sign_p(w,n-w),direct)
        for p in product((0.,.001,.025,.049,.5,1.),repeat=3):
            obs=holm(dict(enumerate(p)))
            for i in range(3):
                ref=max(len(c)*min(p[k] for k in c) for j in range(1,4)
                        for c in combinations(range(3),j) if i in c)
                self.assertEqual(obs[i],min(1,ref))
        self.assertTrue(np.array_equal(np.diff(ranks([1,1,3])),[0,1.5]))


if __name__=="__main__":unittest.main()
