"""Independent synthetic review. No model loading or experiment-data access."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from collections import Counter
import json

from . import abstract,adversarial,finite,objections,signal,two_rivals
from .. import check,solver
from ....phase3d2 import cells,experiment


HERE=Path(__file__).resolve().parent
RESULT=HERE/"checks.json"


def identities():
    paths=sorted(HERE.glob("*.py"))+[Path(m.__file__) for m in (solver,check,cells,experiment)]
    root=HERE.parents[2]
    return {p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths}


def review():
    starts=identities()
    finite_sets=abstract.full()
    totals=Counter()
    for result in finite_sets:
        totals.update({k:v for k,v in result.items() if k!="sizes"})
    directed=objections.cases()
    few=signal.forests(120)
    broader=signal.dominant_rival(80)
    labels=signal.transitions()
    explicit=signal.hand_case()
    random=adversarial.sample(320)
    audited=Counter()
    for c in (directed["tests"],few["run_counts"],broader["runs"],explicit["counts"],random):
        audited.update(c)
    # The weak-dominance hand counterexample is separate from the summary
    # totals. It is intentionally not folded into the fixed-dominance family.
    results=dict(scope="Synthetic integer tables and abstract pointwise support masks only.",
        sources=starts,grid_sweeps=finite_sets,abstract_counts=dict(totals),
        controls=directed,attacks=objections.attacks(),signal_one_rival=few,
        signal_dominant=broader,signal_all_two_rival_statuses=labels,signal_separation=explicit,
        randomized_forests=dict(random),policy_counts=dict(audited),
        finite_obstructions=finite.examples(),mixtures=dict(two_rivals.test(800)))
    if starts!=identities():
        raise ArithmeticError("unfrozen review input")
    return json.loads(json.dumps(results))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    result=review()
    if args.output is not None:
        with args.output.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,sort_keys=True)
    elif result!=json.loads(RESULT.read_bytes()):
        raise ArithmeticError("review drift, compare pinned sources")
    print({k:result[k] for k in ("abstract_counts","attacks","signal_all_two_rival_statuses",
                                  "policy_counts","mixtures")})
