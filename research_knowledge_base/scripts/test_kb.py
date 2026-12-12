"""Focused catalog and refresh regression tests, all using temporary files."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kb
import refresh


def paper(key="sample-one", **overrides):
    row = dict.fromkeys(kb.FIELDS, "verified text")
    row.update(id=key, title="Fixture theorem", authors="Demo Author",
               first_public="2024-01-03", version_date="2025-01-02", verified="2026-12-09",
               identifier="arXiv:2401.01001", url="https://arxiv.org/abs/2401.01001", tier="A",
               tracks=["C"], ratings=dict.fromkeys(kb.SCORES, "3|documented reason"),
               access="abstract", reading="abstract", note="")
    return {**row, **overrides}


def candidate(number, title, published, updated, revision):
    return f"""
    <entry><id>http://arxiv.org/abs/{number}v{revision}</id><title>{title}</title>
     <published>{published}T00:00:00+00:00</published><updated>{updated}T00:00:00+00:00</updated>
     <author><name>Demo Author</name></author><category term="cs.LG"/></entry>"""


ATOM = (
    '<feed xmlns="http://www.w3.org/2005/Atom">'
    + candidate("2401.01001", "Fixture theorem", "2024-01-03", "2026-11-01", 2)
    + candidate("2401.01001", "Fixture theorem", "2024-01-03", "2026-11-04", 3)
    + candidate("2611.01002", "A new fixture", "2026-11-02", "2026-11-02", 1)
    + candidate("2611.01003", "Fixture theorem", "2026-11-03", "2026-11-03", 1)
    + candidate("2612.01004", "After cutoff", "2026-12-11", "2026-12-11", 1)
    + "</feed>"
).encode()


class CatalogTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.database = self.root / "database"
        self.database.mkdir()

    def run_script(self, script, *args):
        return subprocess.run([sys.executable, "-B", str(kb.ROOT / "scripts" / script),
                               *args], capture_output=True)

    def test_validation_rejects_duplicate_versions(self):
        errors = kb.validate(self.root, [paper(), paper("sample-two", title="New title",
                             identifier="arXiv:2401.01001v2", url="https://arxiv.org/abs/2401.01001v2")], [])
        self.assertTrue(any("duplicate identity" in err for err in errors))

    def test_validation_rejects_scalar_and_dangling_edge(self):
        row = paper(reading="deep", note="papers/missing.md")
        del row["method"]
        edge = {"from": "sample-one", "to": "missing", "type": "cite",
                "evidence": "reference list", "locator": "p. 12"}
        errors = kb.validate(self.root, [row], [edge])
        self.assertTrue(any("missing method" in err for err in errors))
        self.assertTrue(any("invalid edge" in err for err in errors))

    def test_build_and_detect_tampered_bibliography(self):
        (self.database / "d.jsonl").write_text(kb.encode_rows([paper()]), encoding="utf-8")
        built = self.run_script("kb.py", "build", "--root", str(self.root))
        self.assertEqual(built.returncode, 0, built.stderr)
        self.assertEqual(self.run_script("kb.py", "verify", "--root", str(self.root)).returncode, 0)
        (self.root / "bibliography" / "library.bib").write_text("", encoding="utf-8")
        checked = self.run_script("kb.py", "verify", "--root", str(self.root))
        self.assertIn(b"stale generated artifact", checked.stderr)

    def test_phase_gate_refuses_incomplete_catalog(self):
        (self.database / "d.jsonl").write_text(kb.encode_rows([paper()]), encoding="utf-8")
        result = self.run_script("kb.py", "build", "--root", str(self.root), "--phase1")
        self.assertIn(b"targets unmet", result.stderr)

    def test_incremental_report_and_history_preserve_data(self):
        curated = self.database / "d.jsonl"
        curated.write_text(kb.encode_rows([paper()]), encoding="utf-8")
        note = self.root / "papers" / "manual.md"
        note.parent.mkdir()
        note.write_text("protected manual note", encoding="utf-8")
        original = curated.read_bytes(), note.read_bytes()
        atom = self.root / "fixture.xml"
        atom.write_bytes(ATOM)
        args = ("--root", str(self.root), "discover", "--since", "2026-10-10",
                "--through", "2026-12-09", "--atom", str(atom))
        result = self.run_script("refresh.py", *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.run_script("refresh.py", *args).stdout, result.stdout)
        report = json.loads(Path(json.loads(result.stdout)["report"]).read_text(encoding="utf-8"))
        self.assertEqual((len(report["new"]), len(report["revised"]), len(report["pending"])), (1, 1, 1))
        self.assertEqual(report["revised"][0]["version"], 3)
        self.assertEqual(report["revised"][0]["old_version_date"], "2025-01-02")
        self.assertEqual(report["revised"][0]["review_tracks"], ["C"])
        self.assertEqual(original, (curated.read_bytes(), note.read_bytes()))
        archive = ("--root", str(self.root), "archive", "--as-of", "2026-12-09")
        first = self.run_script("refresh.py", *archive)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(self.run_script("refresh.py", *archive).stdout, first.stdout)
        initial = json.loads(Path(first.stdout.decode().strip()).read_text(encoding="utf-8"))
        self.assertEqual(initial["documents"]["papers/manual.md"], "protected manual note")
        note.write_text("a later human revision", encoding="utf-8")
        curated.write_text(kb.encode_rows([paper(title="Revised title")]), encoding="utf-8")
        self.assertNotEqual(self.run_script("refresh.py", *archive).stdout, first.stdout)
        self.assertEqual(len(list((self.root / "logs" / "history").glob("*.json"))), 2)

    def test_unknown_version_requires_manual_check(self):
        items, _ = refresh.parse_atom(ATOM)
        result = refresh.classify(items, [paper(version_date="unknown")], [],
                                  "2026-10-10", "2026-12-09")
        self.assertIn("precise local", str(result["pending"]))
        self.assertEqual(result["revised"], [])

    def test_same_day_possible_revision(self):
        items, _ = refresh.parse_atom(ATOM)
        result = refresh.classify(items, [paper(version_date="2026-11-04", arxiv_version=2)], [],
                                  "2026-10-10", "2026-12-09")
        self.assertIn("same-day", str(result["pending"]))
        self.assertEqual(result["revised"], [])

    def test_live_query_window_and_separate_revision_batch(self):
        with patch("refresh.fetch", side_effect=[(ATOM, "first"), (ATOM, "second")]) as fake:
            with patch("refresh.time.sleep"):
                _, provenance = refresh.fetch_live("ti:transformer", "2026-10-10", "2026-12-09",
                                                   [paper()], 1)
        params, version_params = [call.args[0] for call in fake.call_args_list]
        self.assertIn("submittedDate:[202610110000 TO 202612092359]", params["search_query"])
        self.assertEqual(version_params["id_list"], "2401.01001")
        self.assertTrue(provenance["discovery_exhausted"])


if __name__ == "__main__":
    unittest.main()
