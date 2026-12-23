"""Single-process replay; no model or labeling data required."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from . import budget_matching, lp_check, perturbation


HERE = Path(__file__).resolve().parent
FILES = ("audit.py", "budget_matching.py", "lp_check.py", "perturbation.py",
         "../matrix.py", "../cover.py", "../../cover.py", "../../rectangles.py",
         "../../diagnostics/ferrers.py", "../../diagnostics/frontiers.py",
         "../../MATCHING.md", "../../PROOFS.md", "../../diagnostics/FERRERS.md",
         "../../diagnostics/TWO_BUDGETS.md", "TWO_AXES.md", "MATCHING_VECTOR.md")


def hashes():
    return {p: sha256((HERE/p).read_bytes()).hexdigest() for p in FILES}


def run():
    initial = hashes()
    result = dict(matching=budget_matching.run(), lp=lp_check.run(), perturbation=perturbation.run())
    if hashes() != initial:
        raise ArithmeticError("inputs changed while running checks")
    return dict(version=1, sources=initial, checks=result)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    result = run()
    dest = HERE/"results.json"
    if args.write:
        with dest.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    original = json.loads(dest.read_bytes())
    if result["checks"] != original["checks"]:
        raise ArithmeticError("numerical checks changed")
    print(json.dumps(result["checks"], indent=2))
    if result["sources"] != original["sources"]:
        print("Source or scope changed. Inspect hashes before claiming provenance.")
        print([p for p,v in result["sources"].items() if original["sources"].get(p) != v])
