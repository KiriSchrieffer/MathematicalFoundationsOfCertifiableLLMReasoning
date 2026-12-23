"""Phase 3E prospective training. One durable first attempt per locked seed.

From the workspace root use python -B -m experiments.fp_certification.phase3e.train
or add --audit to re-check the original inputs and model payloads without training.
"""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import torch

from ..phase3d2 import lock

HERE = Path(__file__).resolve().parent
GROSS = HERE.parents[1] / "gross_reproduction"
ROOT = HERE / "results"
SUMMARY = ROOT / "training_summary.json"
FREEZE = "07d2cd99273cd0c434e8d6454e32f9b867f437f2408e69cfe6442a5ce7cc9ccb"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def write_blob(path, data):
    with path.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def put(path, record):
    raw = (json.dumps(record, indent=2, allow_nan=False)+"\n").encode("utf8")
    tmp = path.with_suffix(".partial")
    write_blob(tmp,raw)
    check(not path.exists(),f"would overwrite {path}")
    tmp.rename(path)


def preflight():
    check(sys.flags.dont_write_bytecode and __debug__, "run python -B without optimization")
    check(lock.digest(lock.LOCK)==FREEZE,"wrong freeze")
    doc=json.loads(lock.LOCK.read_bytes())
    check(doc["config"]==lock.config() and doc["sources"]==lock.inventory()
          and doc["development_evidence"]==lock.evidence(), "freeze changed")
    check(doc["environment"]==lock.environment(),"environment differs")
    seeds=doc["config"]["cohorts"]["prospective"]
    check(seeds==list(range(50001,50033)),"prospective roster")
    # The frozen script imports scripts.extract, which reads the fixed seed file
    # relative to the working directory at import time.
    cwd=os.getcwd()
    try:
        os.chdir(GROSS)
        sys.path.insert(0,str(GROSS))
        from scripts import train as tr
    finally:
        sys.path.pop(0)
        os.chdir(cwd)
    check(Path(tr.__file__).resolve()==GROSS/"scripts"/"train.py","unexpected trainer")
    check(Path(sys.modules["scripts.extract"].__file__).resolve()==GROSS/"scripts"/"extract.py","seed source")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    check(torch.get_num_threads()==torch.get_num_interop_threads()==1,"thread count")
    check((tr.STEPS,tr.BATCH,tr.DIM,tr.VOCAB,tr.LENGTH)==(3000,128,32,64,4),"training shape")
    return doc,seeds,tr


def inputs(tr,derived):
    train=tr.draw(derived["train"],tr.STEPS*tr.BATCH).numpy()
    test=tr.draw(derived["test"],1024).numpy()
    check(train.dtype==test.dtype==np.int64,"unexpected tensor type")
    check(train.min()>=0 and train.max()<64 and test.min()>=0 and test.max()<64,"unexpected token")
    return train,test


def audit_seed(tr,folder,record):
    for filename,field in [("model.npz","sha256"),("train.csv","log_sha256"),("inputs.npz","input_sha256")]:
        check(lock.digest(folder/filename)==record[field],f"changed file {filename}")
    with np.load(folder/"model.npz",allow_pickle=False) as model:
        check(model.files==list(tr.SHAPES),"seven weights")
        for name,shape in tr.SHAPES.items():
            mat=model[name]
            check(mat.shape==shape and mat.dtype.str=="<f4" and np.isfinite(mat).all(),"bad matrix")
            check(tr.sha(mat.tobytes())==record["matrix_sha256"][name],"matrix hash")
    log=(folder/"train.csv").read_text(encoding="ascii").splitlines()
    check(len(log)==3001 and log[0]=="step,pre_update_loss,pre_update_correct,total","loss log")
    for i,row in enumerate(log[1:],1):
        n,l,h,b=row.split(",")
        check(int(n)==i and np.isfinite(float(l)) and int(b)==128 and 0<=int(h)<=128,"step")
    with np.load(folder/"inputs.npz",allow_pickle=False) as data:
        for name,expected in zip(("train","test"),inputs(tr,record["derived"]),strict=True):
            actual=data[name]
            check(actual.dtype==np.uint8 and np.array_equal(actual,expected),"RNG replay")
            check(tr.sha(actual.astype("<i8").tobytes())==record[name+"_tensor_sha256"],"training inputs")
    for name,val in record["derived"].items():
        check(record[name+"_seed"]==val,"derived seed")


def run(audit):
    doc,seeds,tr=preflight()
    cfg=dict(freeze_sha256=FREEZE,training_source_sha256=lock.digest(Path(tr.__file__)),
             seed_source_sha256=lock.digest(GROSS/"scripts"/"extract.py"),
             driver_sha256=lock.digest(Path(__file__)),architecture=tr.ARCH,
             optimizer="AdamW",hyper=tr.HYPER,deterministic=True,steps=tr.STEPS,batch=tr.BATCH,
             order=list(tr.SHAPES),init_std=tr.STD,device="cpu",dtype="float32",threads=1,interop=1,
             torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),
             inputs="inputs.npz train/test uint8 token rows in draw order. Cast to little-endian int64 for original tensor hashes. Target = row maximum.",
             replay="Use --audit to validate the archived inputs and hashes. Never retrain to replace a first attempt.")
    records=[]
    started=time.perf_counter()
    for seed in seeds:
        folder=ROOT/"prospective"/str(seed)
        info_path=folder/"training.json"
        attempt=folder/"attempt.json"
        derived=doc["config"]["cohorts"]["prospective_derived"][str(seed)]
        if attempt.exists() or audit:
            claim=json.loads(attempt.read_bytes())
            check(claim["seed"]==seed and claim["derived"]==derived and claim["config"]==cfg,"attempt metadata")
            if not info_path.exists():
                raise RuntimeError(f"unclosed first attempt for {seed}, no automatic retraining")
            record=json.loads(info_path.read_bytes())
            check(record["attempt_sha256"]==lock.digest(attempt) and record["seed"]==seed,"attempt digest")
            if record["status"]=="success":
                audit_seed(tr,folder,record)
        else:
            folder.mkdir(parents=True,exist_ok=True)
            check(not any(folder.iterdir()),f"existing artifacts at {folder}")
            claim=dict(seed=seed,derived=derived,started=now(),process=os.getpid(),attempt=1,config=cfg)
            write_blob(attempt,(json.dumps(claim,indent=2,allow_nan=False)+"\n").encode())
            record=dict(seed=seed,derived=derived,attempt_sha256=lock.digest(attempt),attempt=1,
                        process=os.getpid(),started=claim["started"],config=cfg)
            try:
                tx,te=inputs(tr,derived)
                buf=BytesIO()
                np.savez_compressed(buf,train=tx.astype("uint8"),test=te.astype("uint8"))
                write_blob(folder/"inputs.npz",buf.getvalue())
                record.update(input_sha256=tr.sha(buf.getvalue()))
                info,model,log=tr.train_one(seed)
                write_blob(folder/"model.npz",model)
                write_blob(folder/"train.csv",log)
                with np.load(BytesIO(model),allow_pickle=False) as p:
                    matrices={k:tr.sha(p[k].tobytes()) for k in p.files}
                record.update(info)
                record.update(sha256=tr.sha(model),log_sha256=tr.sha(log),matrix_sha256=matrices)
                audit_seed(tr,folder,record)
                record["status"]="success"
            except Exception:
                record.update(status="failed",error=traceback.format_exc())
            record["ended"]=now()
            put(info_path,record)
        records.append(dict(seed=seed,status=record["status"],attempt=record["attempt"],
                           training_sha256=lock.digest(info_path),sha256=record.get("sha256"),
                           seconds=record.get("wall_s"),process=record["process"]))
        print("closed",seed,record["status"],flush=True)
    successes=[x for x in records if x["status"]=="success"]
    check(len({r["sha256"] for r in successes})==len(successes),"duplicate weights detected")
    check(doc["sources"]==lock.inventory() and lock.digest(lock.LOCK)==FREEZE,"source changed")
    payload=dict(config=cfg,records=records,successes=len(successes),failures=len(seeds)-len(successes))
    if audit or SUMMARY.exists():
        saved=json.loads(SUMMARY.read_bytes())
        check(all(saved[k]==val for k,val in payload.items()),"training summary mismatch")
    else:
        put(SUMMARY,dict(**payload,elapsed_s=time.perf_counter()-started,completed=now()))
    print("verified",len(successes),"out of",len(seeds),"first attempts",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    run(parser.parse_args().audit)
