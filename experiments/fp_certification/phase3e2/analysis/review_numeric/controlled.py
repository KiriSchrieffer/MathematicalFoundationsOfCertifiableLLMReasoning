"""Local controls replay and independent scalar checks, restricted to closed obligations."""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import json
import gc

from .common import HERE,I,Record,mem,need,output,sha,cid
from .endpoints import trace,last
from ...numerics import controls,numeric,verify
from ....phase3c import arithmetic as fp
from .... import preflight as ref


def run(row):
    r=Record(row["panel"])
    frontier=[c for c in row["frontier"]["cases"] if c["kind"] in ("H","N")]
    if not row["cases"] and not frontier:
        return dict(seed=r.seed,counters={},examples=[],frontier=[])
    w=r.weights()
    fp.exp_neg.cache_clear()
    context=controls.Controls(w)
    cert=numeric.Numeric(w,bound=context.base)
    check=verify.Checker(w,bound=context.base)
    total=Counter()
    known={}
    examples=[]
    obligations=[]
    def measure(x,j):
        if (x,j) not in known:
            D,z,y=trace(w,x)
            a=last(y,[u[max(x)] for u in w["U"]])["logit"]
            b=last(y,[u[j] for u in w["U"]])["logit"]
            known[x,j]=(D,int(a-b))
        return known[x,j]

    original=r.old("controls.gz")
    tags={v["index"]:v for v in original["cells"]}
    for case in row["cases"]:
        ax=case["axes"]
        j=case["rival"]
        result=context.evaluate(ax,[j])
        record=tags[case["index"]]
        need(result==record["directions"],"fixed numerical control reproduction")
        P=cert.prove(ax,[j])
        full=context.full.prove(ax,[j])
        need(check.verify(ax,[j],P) and check.verify(ax,[j],full),"certificate rejection")
        total["trigger_groups"]+=1
        total["controls"]+=len(case["scores"])
        total["local_proofs"]+=2
        total["rational_witnesses"]+=len(result[0]["witnesses"])
        for x in product(*ax):
            D,gap=measure(x,j)
            ceiling=(D*gap<<40)//I**2
            need(max(case["scores"].values())<=ceiling,"local control exceeds true value")
            total["trigger_visits"]+=1
            total["score_checks"]+=len(case["scores"])
        if (case["status"] in ("H_only","N_only") or
             (case["scores"]["H"]>0>=case["scores"]["H_mixed"]) or
             (case["scores"]["F_31"]>0>=case["scores"]["F"])):
            gaps=[]
            for x in product(*ax):
                D,gap=measure(x,j)
                gaps.append(dict(x=x,actual40=(D*gap<<40)//I**2,actual_raw=gap))
            examples.append(dict(seed=r.seed,index=case["index"],class_pair=case["status"],
                            rival=j,axes=ax,direct=gaps,selected_columns=result[0]["columns"]))

    for case in frontier:
        ax,js=case["axes"],case["rivals"]
        H=context.base.prove(ax,js)
        N=cert.prove(ax,js)
        need(check.verify(ax,js,N),"unverified N")
        need(case["kind"]==("H" if min(e["weighted"] for e in H)>0 else "N"),
             "frontier route")
        for x in product(*ax):
            for j,old,alt in zip(js,H,N,strict=True):
                D,gap=measure(x,j)
                need(max(old["weighted"],alt["weighted"])*I**2<=(D*gap<<40),"frontier score")
        extra=dict(case,H=[a["weighted"] for a in H],N=[a["weighted"] for a in N],
            H_standalone=min(a["weighted"] for a in H)>0,N_standalone=min(a["weighted"] for a in N)>0,
            both_cover=all(max(o["weighted"],n["weighted"])>0 for o,n in zip(H,N,strict=True)))
        need(extra["both_cover"],"no direction proof")
        obligations.append(extra)
        total["frontier_claim_groups"]+=1
        total["frontier_claim_inputs"]+=case["size"]
        sub=("single" if case["size"]==1 else "multi")
        status=("joint" if extra["H_standalone"] and extra["N_standalone"] else
                "H_only" if extra["H_standalone"] else "N_only" if extra["N_standalone"] else "combined")
        total["frontier_"+sub+"_"+status]+=case["size"]
    total["unique_pairs"]=len(known)
    return dict(seed=r.seed,counters=dict(total),examples=examples,frontier=obligations)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    data=json.loads((HERE/"panel.json").read_bytes())
    models=[]
    counts=Counter()
    for i,row in enumerate(data["models"],1):
        out=run(row)
        counts.update(out["counters"])
        models.append(out)
        gc.collect()
        mem()
        if i%16==0:print(i,counts["trigger_groups"],mem(),flush=True)
    paths=[Path(__file__),HERE/"panel.json",HERE/"common.py",HERE/"endpoints.py",
           *(Path(m.__file__) for m in (fp,ref,controls,verify,numeric))]
    doc=dict(scope="Retrospective reconstruction of fixed 4-64 local calls. No current coverage updates.",
             reviewed={p.name:sha(p.read_bytes()) for p in paths},summary=counts,models=models)
    output("controlled.json",doc,args.write)
    print(counts)


if __name__=="__main__":
    main()
