"""Read-only numerical bundle review. --write once creates a new receipt."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip
import json
import os
import unittest

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"

from ...phase3c.checker import require
from . import prospective,rank_review,denominator_check,test_multihead_conflict,test_rotation
from . import isolation_audit,gate_study

HERE=Path(__file__).resolve().parent
R=HERE/"results"
ROOT=HERE.parents[1]
OUTPUT=R/"numerics_audit.json"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    data=p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix==".gz" else data)


def packed(obj):
    return json.loads(json.dumps(obj))


def sources(records):
    places=[HERE,R,HERE.parent,HERE.parent/"fast",HERE.parent/"capacity",ROOT,
            ROOT/"phase3c",ROOT/"phase3d",ROOT/"phase3d2",ROOT/"phase3e"/"report",ROOT/"phase3e"/"results"]
    alias={"driver":"native_faults.py","native":"native.cpp",
           "accelerated":"accelerated.py","arithmetic":"arithmetic.py"}
    count=0
    for name,obj in records.items():
        linked=next(obj[k] for k in ("source","sources","hashes","digests") if k in obj)
        if type(linked) is str:
            linked={"gaps.py":linked}
        for k,expected in linked.items():
            if name=="rank_review.json" and k=="RANK.md":
                # The later prior-art section was added after the original
                # review. The old receipt is immutable. Check the case table
                # independently below, and pin both versions in this receipt.
                continue
            opts=[p/alias.get(k,k) for p in places if (p/alias.get(k,k)).is_file()]
            require(any(sha(t)==expected for t in opts),"stale source "+name+" "+k)
            count+=1
    return count


def run():
    files=sorted([*HERE.glob("*.py"),*HERE.glob("*.cpp")])
    suite=unittest.defaultTestLoader.discover(str(HERE),pattern="test_*.py")
    outcome=unittest.TextTestRunner(verbosity=0).run(suite)
    require(outcome.wasSuccessful() and not outcome.skipped,"test suite failure")
    data={f.name:read(f) for f in sorted(R.iterdir()) if f!=OUTPUT and f.is_file()
                                and (f.name.endswith(".json") or f.name.endswith(".json.gz"))}
    source_count=sources(data)
    rank=data["rank_review.json"]
    for rec in rank["cases"]:
        require(rank_review.check(rec["n"],rec["r"])==rec,"rank case drift")
    require(packed(test_multihead_conflict.result())==data["multihead.json"],"multihead drift")
    rotation=data["rotation.json"]
    for row in rotation["examples"]+rotation["family"]:
        require(test_rotation.witness(row["rotated"],row["t"],test_rotation.F(row["width"]))==row,
                "rotation drift")
    den=data["denominator_states.json.gz"]
    full=0
    F=test_rotation.F
    for model in den["models"]:
        for row in model["records"]:
            packet=[]
            for p in row["partition"]:
                v=tuple(p["probabilities"])
                a,b=F(p["low"]),F(p["high"])
                packet.append((v,(a+b)/2))
                require(denominator_check.interval(row["h"],v)==(a,p["include_low"],b,p["include_high"])
                        and denominator_check.contains_binary(row["h"],v)==p["binary"],"state drift")
            require(denominator_check.verify(row["h"],packet),"invalid partition")
            full+=len(packet)
    require(full==den["summary"]["all"]["tiers"]["continuous"]["states"],"state total")
    for scope in ("legacy","residual"):
        stats=data["gate_"+scope+".json.gz"]
        require(packed(gate_study.summary(scope,stats["models"]))==stats["summary"],"gate totals")
    packet=data["isolation.json.gz"]
    require(packed(isolation_audit.summarize(packet["models"]))==packet["summary"]["total"],
            "local controls totals")
    ids=lambda rows:{(m["cohort"],m["seed"]) for m in rows}
    original=ids(data["triggers.json.gz"]["models"])
    require(len(original)==183,"model count")
    for name in ("gaps.json.gz","gate_legacy.json.gz","gate_residual.json.gz","precision.json",
                 "isolation.json.gz"):
        require(ids(data[name]["models"])==original,"model roster changed")
    return dict(test_count=outcome.testsRun,skipped=len(outcome.skipped),all_passed=True,
        sources={p.name:sha(p) for p in files},linked_sources_verified=source_count,
        receipts={k:sha(R/k) for k in data},lock=prospective.lock_digest(),
        independent_rank_candidates=sum(t["unique"] for t in rank["cases"]),
        rank_original=rank["sources"]["RANK.md"],rank_followup=sha(HERE.parent/"capacity"/"RANK.md"),
        historical_models=len(original),inverse_probability_intervals=full)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    result=run()
    if args.write:
        with OUTPUT.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2)
    else:
        require(result==read(OUTPUT),"bundle drift")
    print({k:v for k,v in result.items() if k not in ("sources","receipts")},
          "receipt sha256",sha(OUTPUT))
