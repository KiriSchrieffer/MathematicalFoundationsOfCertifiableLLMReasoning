"""Check all sealed oracle bindings and classify every top tie."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ...phase3c.checker import require
from ...phase3c.arithmetic import forward
from ..scale.engine import weights
from .binding import verified_ids, HERE, PRIMARY, SECOND_PLAN, SECOND_BUILD
from .calibration import write


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def evidence():
    second=HERE/"reference_v1"
    first=HERE/"v1"
    require(digest(first/"complete.json")==PRIMARY and digest(second/"plan.json")==SECOND_PLAN
            and digest(second/"build.json")==SECOND_BUILD,"initial bindings")
    table=json.loads((second/"complete.json").read_bytes())
    expected=json.loads((second/"plan.json").read_bytes())
    require(len(table["results"])==10 and [r["seed"] for r in table["results"]]==
            [r["seed"] for r in expected["jobs"]],"reference list")
    probes,totals,details=[],Counter(),[]
    for row in table["results"]:
        seed=row["seed"]
        w,_=weights("5-64",seed)
        ids=verified_ids(w,seed)
        record=json.loads((second/str(seed)/"sealed.json").read_bytes())
        counts=record["counts"]
        require(len(counts)==8 and counts[2]==counts[4]==counts[5]==0 and
                sum(counts)==64**5 and counts[0]+len(ids)==64**5,"code histogram")
        seen=set()
        tally=Counter()
        for tie in record["ties"]:
            i=tie["id"]
            tokens=tuple(int(x) for x in np.unravel_index(i,(64,)*5))
            result=forward(w,tokens)
            best=max(result)
            leaders=[j for j,g in enumerate(result) if g==best]
            target=max(tokens)
            require(i not in seen and list(tokens)==tie["x"] and len(leaders)>1 and
                    target==tie["maximum"] and leaders==tie["winners"] and
                    (target in leaders)==tie["target_on_top"] and int(ids[np.searchsorted(ids,i)])==i,
                    "tie entry")
            seen.add(i)
            code=6 if leaders[0]==target else (7 if target in leaders else 3)
            tally[code]+=1
            probes.append(dict(seed=seed,code=code,**tie))
        require(all(counts[c]==tally[c] for c in (3,6,7)), "tie decomposition")
        totals.update(dict(domain=64**5,strict=counts[0],wrong_unique=counts[1],
            target_below_tie=counts[3],target_first_tie=counts[6],target_later_tie=counts[7],
            failed=len(ids)))
        details.append(dict(seed=seed,scan_s=record["scan_only_s"],
          full_s=record["preparation_s"]+record["execution_s"],entries=counts,
          archived=digest(second/str(seed)/"failed.npy.gz")))
    require(totals["failed"]==table["totals"]["failed"] and len(probes)==table["totals"]["top_ties"],
            "whole set mismatch")
    return dict(primary=PRIMARY,secondary=digest(second/"complete.json"),tie_records=probes,
        agreements=details,totals=dict(totals),source=digest(__file__))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    data=evidence()
    path=HERE/"agreement.json"
    if args.write:
        write(path,data)
    require(json.loads(path.read_bytes())==data,"archive differs")
    print(data["totals"])
    print("Full reference seconds",sum(d["full_s"] for d in data["agreements"]))
