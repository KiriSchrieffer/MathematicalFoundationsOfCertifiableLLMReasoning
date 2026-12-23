"""Replace H alone by a valid mixed error envelope, keeping all interval operations fixed."""
from collections import Counter
from itertools import product
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from ..phase3c import arithmetic as fp
from ..phase3c.checker import load_official,require
from . import half
from .experiment import SEEDS, POLICIES, ROOT, wire, sha256
from .summarize import load


def mixed(bound):
    if not 0<=bound<=fp.MAX*fp.ONE:
        raise ArithmeticError("unsupported range")
    if not bound:
        return 0
    return -((-bound)>>24)+(1<<148)


def study(subject,model,ledger):
    # Only replace the radius formula. Same group schedule, trigger and F4 directions.
    owners={}
    pass_mixed=set()
    changed=0
    for i,checks in ledger["proofs"]:
        rec=ledger["records"][i]
        rivals=[z["rival"] for z in checks]
        with patch.object(half,"half",mixed):
            alternative=subject.prove(rec[2],rivals)
        require(all(a["weighted"]<=h["weighted"] for a,h in zip(alternative,checks,strict=True)),
                "H should be no weaker")
        ok=all(a["weighted"]>0 for a in alternative)
        changed+=int(not ok and rec[4])
        for x in product(*rec[2]):
            y=fp.forward(model,x)
            h=[subject.s[x[-1]][j][t] for j,t in enumerate(x)]
            D=0
            for s in h:
                D=fp.rn(D+fp.exp_neg(fp.rn(s-max(h))))
            for c in alternative:
                require(c["weighted"]*fp.ONE**2<=((y[max(x)]-y[c["rival"]])*D<<40),
                        "comparison envelope unsound")
            if rec[4]:
                owners.setdefault(x,rec[5])
            if ok:
                require(rec[4],"mixed gain absent from H")
                pass_mixed.add(x)
    for rec in ledger["records"]:
        if rec[3]:
            for x in product(*rec[2]):
                owners.pop(x,None)
                pass_mixed.discard(x)
    incremental=owners.keys()-pass_mixed
    return dict(half_gain=len(owners),mixed_gain=len(pass_mixed),increment=len(incremental),
                from_multi=sum(owners[x]>1 for x in incremental),calls_changed=changed,
                half_only_examples=sorted(incremental))


def run():
    output={"source":sha256(Path(__file__).read_bytes()).hexdigest(),"models":{},"total":{}}
    for seed in SEEDS:
        w=load_official(seed)
        subject=half.Bound(w)
        report=json.loads((ROOT/"results"/f"pilot-{seed}.json").read_bytes())
        output["models"][str(seed)]={policy:study(subject,w,load(seed,policy,report)) for policy in POLICIES}
    for policy in POLICIES:
        sums=Counter()
        for model in output["models"].values():
            sums.update({k:v for k,v in model[policy].items() if type(v) is int})
        output["total"][policy]=dict(sums)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    save=p.parse_args().write
    data=run()
    path=ROOT/"results"/"ablation.json"
    if save:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,indent=2)
    else:
        require(wire(data)==wire(json.loads(path.read_bytes())),"ablation mismatch")
    print(data["total"])
