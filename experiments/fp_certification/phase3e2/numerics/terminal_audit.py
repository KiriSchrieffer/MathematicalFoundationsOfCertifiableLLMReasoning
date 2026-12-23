"""Selected real-width cells for the two-sided terminal, decided before scalar checks."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json

from ... import preflight as reference
from ...phase3c import arithmetic,checker,small
from ...phase3d2.experiment import wire
from . import terminal,test_terminal


def cases(front):
    _,s,_=front
    k=len(s[0])
    # Extrema of the per-position score on predeclared target levels. Some
    # groups can change maximum, others are controlled by the final query.
    for q in (3,8,17,23,31,38,47,52,59,63):
        m=q
        rivals=sorted({q-1,(q+1)%64})
        rows=[]
        for i in range(k-1):
            vals=s[q][i]
            row=sorted(range(q+1),key=lambda t:(vals[t],t))
            rows.append(sorted({row[0],row[-1]}))
        yield rows+[[q]],rivals
        for r in (0,-1):
            yield [[axis[r]] for axis in rows]+[[q]],rivals


def evaluate(name,w):
    fr=arithmetic.front(w)
    jobs=[]
    for axes,rivals in cases(fr):
        q=axes[-1][0]
        scores=[[fr[1][q][i][t] for t in row] for i,row in enumerate(axes)]
        varies=max(map(min,scores))!=max(map(max,scores))
        result=terminal.decide(w,fr,axes,rivals)
        jobs.append(dict(axes=axes,rivals=rivals,varies=varies,result=result))
    seal=sha256(wire(jobs)).hexdigest()
    counts=Counter()
    @lru_cache(None)
    def ref(x):
        return reference.forward(w,x)
    for job in jobs:
        axes,rs,answer=job["axes"],job["rivals"],job["result"]
        checker.require(test_terminal._ref_profile(w,fr,axes,rs)==answer,"reference box mismatch")
        counts["cells"]+=1
        counts["varying_peak"]+=int(job["varies"])
        counts["direct"]+=int(answer is not None)
        counts["direct_varying"]+=int(job["varies"] and answer is not None)
        if all(len(a)==1 for a in axes):
            checker.require(answer is not None,"unresolved singleton")
            counts["singletons"]+=1
        for x in product(*axes):
            y=ref(x)
            test_terminal.check_actual(answer,y,max(x),rs)
            counts["visits"]+=1
    counts["unique"]=ref.cache_info().currsize
    return dict(name=name,weight=sha256(wire(w)).hexdigest(),choices=seal,
                classes=len(w["E"]),dim=len(w["O"]),k=len(w["P"]),counts=dict(counts),records=jobs)


def main():
    cli=ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    paths=[Path(__file__),*(Path(m.__file__) for m in (arithmetic,reference,checker,small,terminal,test_terminal))]
    report=dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in paths})
    report.update(small_domain=dict(test_terminal.exhaustive()),midpoints=test_terminal.stress())
    with patch.object(reference,"exp_negative",lru_cache(None)(reference.exp_negative)):
        models=[evaluate("old-official-"+str(s),checker.load_official(s)) for s in (123,17194,1951)]
        models.append(evaluate("untrained-synthetic",small.synthetic(64,5,32,0)[0]))
    summary=Counter()
    for row in models:
        summary.update(row["counts"])
    report.update(models=models,summary=dict(summary))
    path=Path(__file__).parent/"results"/"terminal.json"
    if args.write:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2)
    else:
        checker.require(json.loads(path.read_bytes())==report,"terminal receipt mismatch")
    print(report["small_domain"],report["midpoints"],report["summary"])


if __name__=="__main__":
    main()
