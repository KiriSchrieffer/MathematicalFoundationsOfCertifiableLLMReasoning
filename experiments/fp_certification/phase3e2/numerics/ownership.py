"""Post hoc earliest H/N agreement and direct stage assignment on the fixed old list."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import gzip
import json
from ...phase3c.checker import require
from ...phase3e.worker import ROOT
from .isolation_audit import cid,sources

HERE=Path(__file__).parent
DATA=HERE/"results"


def load(name):
    return json.loads(gzip.decompress((DATA/(name+".json.gz")).read_bytes()))


def audit():
    packet=load("isolation")
    trigger=load("triggers")
    require(packet["sources"]==sources(),"replay sources")
    models={}
    by={}
    examples=[]
    for left,right in zip(packet["models"],trigger["models"],strict=True):
        cohort=left["cohort"]
        require((cohort,left["seed"],left["ledger"])==
                (right["cohort"],right["seed"],right["signal_digest"]),"trigger model")
        if not left["cells"]:
            continue
        raw=(ROOT/cohort/str(left["seed"])/"signal.json.gz").read_bytes()
        require(sha256(raw).hexdigest()==left["ledger"],"historical ledger")
        rows=json.loads(gzip.decompress(raw))["records"]
        baseline={cid(x) for r in rows if r[3] for x in product(*r[2])}
        counts=Counter()
        first={}
        for call,reference in zip(left["cells"],right["comparisons"],strict=True):
            index=call["index"]
            require(index==reference["index"] and len(call["directions"])==1,"single-rival audit contract")
            record=call["directions"][0]
            s=record["scores"]
            for method,name in (("H","H"),("N","adaptive"),("S","dual"),("F","focus")):
                require((s[method]>0)==reference["flags"][name],"stage disagreement")
            n=call["size"]
            typ="multi" if n>1 else "singleton"
            tier="none"
            if s["P"]>0:
                tier="prefix"
            elif n>1 and s["S"]>0:
                tier="signed"
            elif n>1 and s["F"]>0:
                tier="focus"
            require((tier!="none")==reference["flags"]["adaptive"],"tier disagreement")
            counts["direct_"+typ+"_"+tier]+=1
            if tier=="none":
                continue
            h=s["H"]>0
            counts["direct_"+typ+"_"+tier+("_H" if h else "_no_H")]+=1
            for x in product(*rows[index][2]):
                id_=cid(x)
                if id_ not in baseline:
                    first.setdefault(id_,(index,n,tier,h))
        require(len(first)==left["scores"]["N"]["net"],"net mismatch")
        for token,(index,n,tier,h) in first.items():
            status=left["ownership"].get(str(token),{}).get("kind","simultaneous")
            require(h==(status=="simultaneous"),"unexpected H comparison")
            typ="multi" if n>1 else "singleton"
            counts["first_"+typ+"_"+tier]+=1
            counts["first_"+typ+"_"+tier+"_"+status]+=1
            if not h:
                examples.append(dict(seed=left["seed"],panel=cohort,token=token,tier=tier,
                                   kind=status,index=index,n=n))
        models[(cohort,left["seed"])]=counts
    for lab in ("official","prospective","total"):
        ctr=Counter()
        for (cohort,seed),v in models.items():
            if lab=="total" or cohort==lab:
                ctr.update(v)
        by[lab]=dict(ctr)
    return dict(scope="Old fixed signal triggers, one unresolved rival per cell. N first-credit by level order.",
                summary=by,different=examples,
                sources={p.name:sha256(p.read_bytes()).hexdigest() for p in
                         (Path(__file__),DATA/"triggers.json.gz",DATA/"isolation.json.gz")})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    doc=audit()
    location=DATA/"ownership.json"
    if args.write:
        with location.open("x",encoding="utf8",newline="\n") as f:
            json.dump(doc,f,indent=2)
    else:
        require(json.loads(location.read_bytes())==doc,"changed ownership output")
    print(doc["summary"]["total"])
