"""Exercise the frozen computation and post-seal verifier on existing model files."""
from hashlib import sha256
import gzip
from io import BytesIO
import json
from pathlib import Path
import unittest
import subprocess
import shutil

import numpy as np

from ...phase3c.checker import decode, ONE
from ...phase3c import arithmetic as fp
from ..scale.engine import weights
from . import engine as e, binding as b
from .calibration import exps


def fake_archive(values):
    blob=BytesIO()
    a=np.array(values,dtype="<u4")
    np.save(blob,a,allow_pickle=False)
    data=gzip.compress(blob.getvalue(),mtime=0)
    class Record:
        def read_bytes(self):
            return data
        name="in-memory"
    return Record(),dict(dtype="<u4",shape=list(a.shape),bytes=len(data),
                         raw=sha256(a).hexdigest(),sha256=sha256(data).hexdigest())


class Binding(unittest.TestCase):
    def test_fake_receipts(self):
        for data in ([3,3],[2,1],[2,b.DOMAIN]):
            rec,meta=fake_archive(data)
            with self.assertRaises(ValueError):
                b._array(rec,meta,2)
        rec,meta=fake_archive([0,1,b.DOMAIN-1])
        self.assertEqual(b._array(rec,meta,3).tolist(),[0,1,b.DOMAIN-1])
        for key,value in (("raw","0"*64),("sha256","0"*64),("shape",[1]),("dtype","<i4")):
            with self.assertRaises(ValueError):
                b._array(rec,dict(meta,**{key:value}),3)

    def test_model_binding(self):
        w,_=weights("5-64",50)
        with self.assertRaises(ValueError):
            b.verified_ids(w,104,repeat=False)
        with self.assertRaises(ValueError):
            b.verified_ids(weights("4-64",50)[0],50,repeat=False)
        with self.assertRaises(ValueError):
            b.verified_ids(w,True,repeat=False)
        ids=b.verified_ids(w,50)
        self.assertFalse(ids.flags.writeable)
        self.assertEqual(ids.dtype,np.uint32)
        self.assertTrue(np.array_equal(ids,b.verified_ids(w,50,repeat=False)))

    def test_normalization(self):
        bits=[0,1,2,0x7fffff,0x800000,0x800001,0x3f800000,0x7f7fffff]
        bits += [(1<<31)+x for x in bits if x]
        values=[decode(x) for x in bits]
        self.assertEqual(e.as_float(values).view("<u4").tolist(),bits)
        a=0xb504f3
        self.assertLess((2*a-1)**2,32*2**44)
        self.assertLess(32*2**44,(2*a+1)**2)


class Hardware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard=e.build()
        cls.lib=cls.guard.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.guard.__exit__(None,None,None)

    def test_assembly(self):
        code=subprocess.check_output([shutil.which("objdump"),"-d",self.lib._name],text=True)
        for pattern in ("vfmadd","vfmsub","vfnmadd","vfnmsub"):
            self.assertNotIn(pattern,code)

    def test_exp(self):
        audit=exps(self.lib)
        self.assertEqual(audit,json.loads((e.HERE/"results"/"calibration_v1.json").read_bytes())[
                        "fallback_tests"])
        # One near-midpoint exponent, represented directly as an array of
        # input gaps. This is an operator test, not a weight or model trial.
        s=np.zeros((64,4,64),np.float32)
        s[0,0,0]=-(2.0**-25)
        lut=np.empty((64,193,193),np.float32)
        counts=np.zeros(2,np.uint64)
        self.assertEqual(self.lib.lookup(4,s,lut,counts,0),0)
        self.assertGreater(int(counts[1]),0)
        self.assertEqual(int(float(lut[0,1,0])*ONE),fp.exp_neg(-(ONE>>25)))

    def test_sorted_masks(self):
        mask=np.array([3,(1<<64)-1,0,(1<<63)+1],np.uint64)
        self.assertEqual(e.unpack(self.lib,mask).tolist(),[0,1,*range(64,128),192,255])
        mask[:]=0
        self.assertEqual(e.unpack(self.lib,mask).size,0)

    def test_bad_windows(self):
        front=e.prepare(self.lib,weights("4-64",50)[0])
        bad=np.zeros(128,np.uint64)
        for q0,q1,start,n in ((-1,1,0,64),(1,1,0,64),(0,65,0,64),(0,1,1,64),
                              (0,1,0,63),(0,1,64,128),(0,1,0,0)):
            with self.assertRaises(ValueError):
                e.run_block(self.lib,front,bad,None,q0,q1,start,n)

    def test_all_top_ties(self):
        root=e.HERE/"results"/"reference_v1"
        totals=json.loads((root/"complete.json").read_bytes())
        count=0
        for record in totals["results"]:
            seed=record["seed"]
            target=json.loads((root/str(seed)/"sealed.json").read_bytes())
            w,_=weights("5-64",seed)
            check=b.verified_ids(w,seed)
            if not target["ties"]:
                continue
            front=e.prepare(self.lib,w)
            bad=np.zeros(64**4,np.uint64)
            for tie in target["ties"]:
                case=tie["x"]
                index=tie["id"]
                q,offset=case[-1],index>>6
                self.assertEqual(np.ravel_multi_index(tuple(case),(64,)*5),index)
                self.assertEqual(int(check[np.searchsorted(check,index)]),index)
                logits=fp.forward(w,case)
                self.assertEqual(tie["winners"],[p for p,g in enumerate(logits) if g==max(logits)])
                for variant in range(4):
                    bad[offset]=0
                    _,scores=e.run_block(self.lib,front,bad,None,q,q+1,offset&-64,64,variant,True)
                    self.assertTrue(int(bad[offset])&(1<<q))
                    self.assertTrue(np.array_equal(scores[offset&63],e.as_float(logits)))
                count+=1
        self.assertEqual(count,totals["totals"]["top_ties"])


if __name__=="__main__":
    unittest.main()
