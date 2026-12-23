"""Positive and negative controls on receipt copies. Never execute the models."""
from copy import deepcopy
from unittest.mock import patch
import unittest

from experiments.fp_certification.phase3e import integrity as mod


@unittest.skipUnless((mod.ROOT/"official/123/resource.json").exists(), "requires the sealed 123 receipt")
class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=mod.ROOT/"official"/"123"
        cls.a=mod.read(cls.folder/"assessment.json")
        cls.s=mod.read(cls.folder/"seal.json")["production"]
        cls.work=mod.digest(mod.HERE/"worker.py")

    def verify(self):
        return mod.verify_case(self.folder,"official",123,self.s["archive"],self.s["weights"],self.work)

    def test_development_case_and_raw_digests(self):
        result=self.verify()
        self.assertEqual(result["status"],"verified")
        self.assertTrue(result["development"])
        self.assertEqual((result["signal_half"],result["signal_base"]),(16732065,16731986))

    def test_corrupt_raw_evidence(self):
        valid=mod.digest
        def changed(path, *, raw=False):
            if path.name=="middle.json.gz" and raw:
                return "0"*64
            return valid(path,raw=raw)
        with patch.object(mod,"digest",side_effect=changed), self.assertRaisesRegex(ValueError,"raw replay digest"):
            self.verify()

    def test_broken_counts_rejected(self):
        for path in (("false_accepted",), ("prior",), ("policies","signal","levels",1,"gain_low"),
                     ("policies","middle","levels",3,"base_missed"),
                     ("pairs","levels",4,"gained"), ("pairs","levels",2,"base","net_pp"),
                     ("policies","middle","budgets","4096","windows"),
                     ("policies","signal","budgets","32768","mixed_total"),
                     ("policies","signal","levels",4,"uniform_gain_multi"),
                     ("policies","middle","levels",1,"half_single"),
                     ("policies","middle","levels",0,"gain_multi"),
                     ("policies","signal","levels",4,"half_over_mixed"),
                     ("exact","rivals"),("exact","policies","signal","details",0,"projection_gap44")):
            obj=deepcopy(self.a)
            rec=obj
            for key in path[:-1]:
                rec=rec[key]
            rec[path[-1]]+=3000
            with self.subTest(path=path), self.assertRaises(ValueError):
                mod.levels(obj,self.s)

    def test_bad_metadata_rejected(self):
        valid=mod.read
        for filename,change in (("warm.json",lambda x:x["orders"].pop()),
                                ("warm.json",lambda x:x["tests"]["middle"].pop()),
                                ("sealed.json",lambda x:x.update(wall_s=301.0)),
                                ("resource.json",lambda x:x.update(supervisor_peak_bytes=mod.LIMIT+1)),
                                ("truth.json",lambda x:x.update(strict=0,failed=mod.DOMAIN)),
                                ("truth.json",lambda x:x.update(workers=2)),
                                ("complete.json",lambda x:x["files"].pop("low.npy")),
                                ("seal.json",lambda x:x["replay"]["common"].update(exp_pairs=1))):
            def altered(path):
                obj=valid(path)
                if path.name==filename:
                    change(obj)
                return obj
            with self.subTest(filename=filename), patch.object(mod,"read",side_effect=altered), self.assertRaises(ValueError):
                self.verify()

    def test_isolation_keeps_denominator(self):
        good=self.verify()
        rows=[good,dict(status="quarantined"),dict(status="pending")]
        t=mod.totals(rows)
        self.assertEqual((t["planned"],t["checked"],t["full_domain"]),(3,1,3*mod.DOMAIN))
        self.assertEqual(t["conservative_signal_pct"],100*good["signal_half"]/(3*mod.DOMAIN))

    def test_model_digest_and_training_receipt(self):
        path=mod.ROOT/"prospective"/"50001"
        summary=mod.read(mod.ROOT/"training_summary.json")
        entry=summary["records"][0]
        seeds=mod.read(mod.lock.LOCK)["config"]["cohorts"]["prospective_derived"]
        info=mod.prospect(path,50001,entry,summary["config"],seeds["50001"])
        self.assertEqual(len(mod.validate_weights(path/"model.npz",entry["sha256"],info["matrix_sha256"])),64)
        with self.assertRaises(ValueError):
            mod.validate_weights(path/"model.npz","1"*64,info["matrix_sha256"])
        with self.assertRaises(ValueError):
            mod.prospect(path,50001,dict(entry,attempt=2),summary["config"],seeds["50001"])


if __name__=="__main__":
    unittest.main()
