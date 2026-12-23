"""Turn the archived 44-bit bias bound into exact sign and strict-gap statements."""
from collections import Counter
from pathlib import Path
from fractions import Fraction as F
import argparse
import json
from .common import Record,HERE,need,output,sha,roster,mem


ERROR=2112


def audit():
    panel=json.loads((HERE/"panel.json").read_bytes())
    totals=Counter()
    profiles={}
    witnesses={}
    per_model=[]
    for seed,meta in zip(roster(),panel["models"],strict=True):
        r=Record(seed)
        need(r.status["audit"]==meta["audit_sha256"] and seed==meta["panel"],"archive changed")
        before=r.old("pre_f4/pre_f4.json.gz")["parts"]
        after=r.old("pre_f4/paired_f4.json.gz")["parts"]
        data={}
        for k in ("in","out","full","refine"):
            load=Counter()
            for i,(x,y) in enumerate(zip(before[k]["minimum44"],after[k]["minimum44"],strict=True)):
                need(x<=y,"projection")
                if x>=16:
                    need(y>=16,"lower nesting")
                    load["exact_both_positive"]+=1
                    cand=(x,seed,i)
                    key=f"{k}_smallest_accept_F3"
                    if key not in witnesses or cand<witnesses[key]:
                        witnesses[key]=cand
                else:
                    need(y+ERROR<0,"check raw values directly before reporting")
                    load["exact_both_negative"]+=1
                    cand=(y,seed,i)
                    key=f"{k}_largest_reject_F4"
                    if key not in witnesses or cand>witnesses[key]:
                        witnesses[key]=cand
                load["large_raw_gap"]+=int(y-x>ERROR)
                load["nearby"]+=int(y-x<=ERROR)
                load["over_200"]+=int((y>>4)-(x>>4)>200)
                candidate=(y-x,seed,i)
                key=f"{k}_largest_difference"
                if key not in witnesses or candidate>witnesses[key]:
                    witnesses[key]=candidate
            need(load["over_200"]==meta["forecast"]["by_part"][k]["beyond"],"mechanism drift")
            need(load["exact_both_positive"]==meta["forecast"]["by_part"][k]["F3_groups"],"positives")
            totals.update(load)
            profiles.setdefault(k,Counter()).update(load)
            data[k]=dict(load)
        per_model.append(dict(seed=seed,checked=data))
        mem()
    worst=max(v[0] for k,v in witnesses.items() if k.endswith("largest_reject_F4"))
    bound=F(worst+ERROR,1<<44)
    need(bound<0,"bad sign")
    return dict(error_cap44=ERROR,counts=totals,by_part=profiles,models=per_model,
                extreme44_seed_group=witnesses,worst_upper_exact=str(bound),
                source={p.name:sha(p.read_bytes()) for p in (Path(__file__),HERE/"panel.json",HERE/"common.py")})


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    doc=audit()
    output("precision.json",doc,args.write)
    print(doc["counts"],doc["by_part"],doc["extreme44_seed_group"],doc["worst_upper_exact"])
