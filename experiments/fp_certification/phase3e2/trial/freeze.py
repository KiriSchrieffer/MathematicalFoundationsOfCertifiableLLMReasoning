"""Create a non-replacing prospective lock or verify the entire specification."""
from .config import (ROOT,FP,GROSS,OUT,TRAIN,LOCK,OLD,CPU,RESAMPLES,BOOT,SIZES,require,
                      queue,parts,now,digest,read,wire,put,background)
from ..scripts import paired,restore
from ..scale import bench,chosen
from ..numerics import prospective
from ..fast.standalone import source
from ...phase3d2 import lock
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import json


def inventory():
    names={
        "configs/PROSPECTIVE.md","configs/SPEED.md","configs/SCALE.md","configs/CHOICE.md",
        "configs/GOAL_ORIGINAL.txt","heterogeneity/PROTOCOL.md","heterogeneity/params.json",
        "heterogeneity/freeze.json","numerics/results/pre_f4.lock.json","numerics/PROSPECTIVE.md",
        "numerics/RESULTS.md","numerics/ROTATION.md","fast/SOUNDNESS.md","scale/CHAIN.md",
        "scale/THEORY.md","results/choice_v1/design.json","results/scale_v1/design.json",
        "results/paired_v1/design.json","results/choice_small.json","results/scale_small_coarse.json",
        "results/sparse_small_column.json","results/sparse_small_pair.json","results/small.json",
        "results/historical_v2/design.json","results/historical_v2/summary.json",
        "../phase3e/release.json","../phase3d2/freeze.json","../preflight.py",
        "../../gross_reproduction/scripts/extract.py","../../gross_reproduction/scripts/train.py"
    }
    for sub in ["","trial","capacity","diagnostics","numerics","heterogeneity","fast","verification",
                "exhaustive","scale","scripts","../phase3c","../phase3d","../phase3d2","../phase3e",
                "../../gross_reproduction/proofs"]:
        for f in (ROOT/sub).iterdir():
            if f.is_file() and f.suffix in (".hpp",".py",".cpp",".h"):
                names.add((sub+"/" if sub else "")+f.name)
    names.update(paired.ALGORITHM)
    for shape,_ in SIZES:names.add("../../gross_reproduction/models/"+shape+".json")
    return {x:digest(ROOT/x) for x in sorted(names)}


def validate_methods():
    require(read(ROOT/"results/scale_v1/design.json")==bench.design(),"scale lock")
    require(read(ROOT/"results/choice_v1/design.json")==chosen.design(),"choice lock")
    require(paired.design()==read(ROOT/"results/paired_v1/design.json"),"paired lock")
    require(digest(ROOT/"heterogeneity/freeze.json")==
            "73160cd7a69c849fe7758e3e808bce40ba01ea2cba9421cd572ee4a09ddf6a72","P7 lock")
    require(digest(ROOT/"heterogeneity/params.json")==
            "5a4850bca0b7f2dd75670fb28f36b847fe31797635c451af4ef42d8ea9e75ebf","P7 parameters")
    require(prospective.lock_digest()=="cdeb2bf4156d38995f9bcd935e1cbd518b6b33004fa9c1ccfdf1cec9faa53f31",
            "pre-F4 lock")
    check=read(FP/"phase3d2/freeze.json")
    require(check["sources"]==lock.inventory() and check["environment"]==lock.environment(),"legacy context")
    for key,signature in restore.FILES.items():require(digest(FP/key)==signature,"old archive")


def config():
    require(sys.flags.dont_write_bytecode and __debug__,"python -B, no optimized asserts")
    validate_methods()
    return dict(enrollment=queue(),sources=inventory(),environment=lock.environment(),
         unit=sha256(source().encode("utf8")).hexdigest(),settings=dict(model_s=1800,memory_bytes=4*2**30,
         process_cap=8,min_free=3*2**30,repeats={"4-64":3,"5-64":1},paired_logical_core=CPU,train_workers=4,
         bootstrap_seed=BOOT,replicates=RESAMPLES,uniform=256,directed=32,targets=[.8,1.0,.1],
         unit_of_analysis="model",familywise=.05,version="3E.2-independent-v1"))


def verify():
    saved=read(LOCK)
    require(saved["protocol"]==config(),"phase3e2 prospective manifest mismatch")
    return saved["protocol"]


def freeze():
    require(not OUT.exists() and not LOCK.exists(),"prior version, samples or outcomes exist")
    # Validate every old release item once more before first training.
    old=restore.audit()
    require(old["bounds"]==read(ROOT/"logs/restored.json")["bounds"],"prior outcomes drift")
    doc=config()
    require(len(doc["enrollment"]["ordered"])==208 and not doc["enrollment"]["skipped"],"enrollment changes")
    put(LOCK,dict(utc=now(),old_items=old["reverified"],protocol=doc))
    return verify()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    p.add_argument("--dry",action="store_true")
    a=p.parse_args()
    background()
    doc=config() if a.dry else freeze() if a.create else verify()
    print("models",len(doc["enrollment"]["ordered"]),"sources",len(doc["sources"]),
          "unit",doc["unit"],"status",digest(LOCK) if LOCK.is_file() else "not locked")
