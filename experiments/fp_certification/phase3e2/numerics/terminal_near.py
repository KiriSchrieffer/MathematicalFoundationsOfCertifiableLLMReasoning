"""Narrow-pivot stress supplement to the previously sealed wide-range suite."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from argparse import ArgumentParser
from itertools import product
from functools import lru_cache
from unittest.mock import patch
import json

from ... import preflight as ref
from ...phase3c import arithmetic as fp,checker,small
from ...phase3d2.experiment import wire
from . import terminal,test_terminal,terminal_audit


def cells(front):
    """All q=m. Closest adjacent scores that still cause an M transition.

    Fix other free positions at the minimum available score. Use two immediate
    label neighbors. Selection never uses values, readout, predictions or F0.
    """
    _,s,_=front
    for q in range(1,64):
        low=[min(range(q+1),key=lambda a:r[a]) for r in s[q][:-1]]+[q]
        peaks=[s[q][i][t] for i,t in enumerate(low)]
        opts=[]
        for i,table in enumerate(s[q][:-1]):
            other=max(p for k,p in enumerate(peaks) if k!=i)
            candidates=sorted((max(table[t],other),t) for t in range(q+1))
            for (a,l),(b,h) in zip(candidates,candidates[1:]):
                if a!=b:
                    opts.append((b-a,i,l,h))
        if opts:
            gap,pos,a,b=min(opts)
            axes=[[t] for t in low]
            axes[pos]=sorted([a,b])
            yield q,axes,sorted({q-1,(q+1)%64}),gap


def evaluate(name,w):
    front=fp.front(w)
    rows=[dict(q=q,axes=axes,rivals=rs,pivot_gap=gap,decision=terminal.decide(w,front,axes,rs))
          for q,axes,rs,gap in cells(front)]
    sealed=sha256(wire(rows)).hexdigest()
    counts=Counter(calls=len(rows))
    for row in rows:
        ax,rs,d=row["axes"],row["rivals"],row["decision"]
        checker.require(d==test_terminal._ref_profile(w,front,ax,rs),"changed endpoint")
        xs=list(product(*ax))
        peaks=[max(front[1][x[-1]][i][t] for i,t in enumerate(x)) for x in xs]
        checker.require(len(xs)==2 and max(peaks)-min(peaks)==row["pivot_gap"]>0,"variable peak")
        counts["resolved" if d is not None else "unknown"]+=1
        for x in xs:
            y=ref.forward(w,x)
            test_terminal.check_actual(d,y,max(x),rs)
            counts["visits"]+=1
    return dict(model=name,weights=sha256(wire(w)).hexdigest(),sealed=sealed,counts=dict(counts),rows=rows)


def main():
    cli=ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    files=[Path(__file__),*(Path(m.__file__) for m in (fp,ref,terminal,test_terminal,small,checker))]
    with patch.object(ref,"exp_negative",lru_cache(None)(ref.exp_negative)):
        entries=[evaluate(str(s),checker.load_official(s)) for s in (123,17194,1951)]
        entries.append(evaluate("untrained-synthetic",small.synthetic(64,5,32,0)[0]))
    doc=dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},models=entries,
        scope="Post hoc narrow-pivot supplement. No change to the wide-range audit.")
    location=Path(__file__).parent/"results"/"terminal_near.json"
    if args.write:
        with location.open("x",encoding="utf8",newline="\n") as f:
            json.dump(doc,f,indent=2)
    else:
        checker.require(json.loads(location.read_bytes())==doc,"changed near receipt")
    print([(r["model"],r["counts"]) for r in entries])


if __name__=="__main__":
    main()
