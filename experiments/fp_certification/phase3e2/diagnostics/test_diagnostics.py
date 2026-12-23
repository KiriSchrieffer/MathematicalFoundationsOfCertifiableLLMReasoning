"""Cross-archive tests for every selected terminal and primary key."""
from fractions import Fraction as F
from itertools import product
import json
import sqlite3
import unittest

from experiments.fp_certification.phase3e2.diagnostics.frozen import identifier,decode,sha,cases
from experiments.fp_certification.phase3e2.diagnostics.report import (
    load,ROOT,collect,csv_data,wire,
)


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models=load()
        cls.archive=json.loads((ROOT/"frontiers.json").read_bytes())

    def test_machine_tables(self):
        tables,geom,stats=collect()
        for k,v in tables.items():
            self.assertEqual(csv_data(v),(ROOT/f"{k}.csv").read_bytes())
        self.assertEqual(wire(geom),(ROOT/"geometry.json").read_bytes())
        self.assertEqual(json.loads(wire(stats)),json.loads((ROOT/"summary.json").read_bytes()))

    def test_group_and_path(self):
        for model in self.models:
            groups={g["key"]:g for g in model["groups"]}
            for g in groups.values():
                ids={identifier(x) for x in product(*g["axes"])}
                self.assertEqual(ids,set(g["positives"])|set(g["failures"]))
                self.assertEqual(len(ids),len(g["positives"])+len(g["failures"]))
                if g["failures"]:
                    self.assertIn(g["path"][-1]["f4_minimizer"],g["failures"])
                for state in g["path"]:
                    self.assertFalse(state["old_ok"])
                    self.assertGreaterEqual(state["gate_ticks44"],state["f4_ticks44"])
                    self.assertTrue(ids.issubset({identifier(x) for x in product(*state["axes"])}))
            for row in model["inputs"]:
                self.assertEqual(tuple(row["x"]),decode(row["input_id"]))
                self.assertGreater(F(row["margin"]),0)
                g=groups[row["cell"]]
                self.assertIn(row["input_id"],g["positives"])
                if row["nearest_failure"]:
                    bad=row["nearest_failure"]
                    self.assertIn(bad["id"],g["failures"])
                    self.assertLessEqual(F(bad["margin"]),0)
                hit=next(z for z in row["signed_errors"] if z["rival"]==row["rival"])
                self.assertEqual(F(row["margin"]),F(hit["center"])+sum(F(x) for x in hit["signed"].values()))

    def test_continuations_are_sound_in_selection(self):
        for model in self.models:
            for g in model["groups"]:
                by_depth={}
                for trial in g["continuation"]:
                    xs={identifier(x) for x in product(*trial["axes"])}
                    self.assertEqual(len(xs),trial["size"])
                    arm=trial["verdict"]
                    if any(arm.values()):
                        self.assertTrue(xs.issubset(g["positives"]))
                    self.assertTrue(arm["F4"]<=arm["H"]<=arm["P0"]<=arm["P31"])
                    d=trial["extra_depth"]
                    active,pending=by_depth.setdefault(d,(set(),set()))
                    self.assertFalse(active&xs)
                    active.update(xs)
                    if not arm["F4"] and len(xs)>1:
                        pending.update(xs)
                self.assertEqual(by_depth[0][0],set(g["positives"]+g["failures"]))
                for d in range(1,len(by_depth)):
                    self.assertEqual(by_depth[d][0],by_depth[d-1][1])
                self.assertFalse(by_depth[len(by_depth)-1][1])

    def test_oracle_and_sql(self):
        c=self.archive["curves"]
        for name,goal in (("truth",(182,517)),("F4",(179,478)),("H",(186,492)),("P0",(184,497)),("P31",(184,517))):
            self.assertEqual((len(c[name])-1,c[name][-1]),goal)
        for key in ("truth","F4"):
            v=c[key]
            self.assertTrue(all(a+d<=b+c for a,b,c,d in zip(v,v[1:],v[2:],v[3:])))
        conn=sqlite3.connect((ROOT/"failures.sqlite3").as_uri()+"?mode=ro",uri=True)
        try:
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0],"ok")
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM misses").fetchone()[0],517)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM counterexample").fetchone()[0],485)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM groups").fetchone()[0],158)
            self.assertFalse(conn.execute("PRAGMA foreign_key_check").fetchall())
        finally:
            conn.close()


if __name__=="__main__":
    unittest.main()
