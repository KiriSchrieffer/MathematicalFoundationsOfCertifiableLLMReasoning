"""Additional frozen experiment for the later information model.

The original 208 trial weights and outcomes are never opened. Only its
pre-training seed allocation and locked program identities are consulted.
"""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"
from pathlib import Path
from io import BytesIO
from hashlib import sha256
from time import perf_counter
import json
import traceback
import argparse
import sys
import numpy as np
import psutil
from . import study,deploy
from .referee import policy
from ..trial import config,training
from ..exhaustive import engine as f0
from ..fast import packet
from ..guard import bench as preserved
from ..distribution import ranks as order
from .. import accelerated as native
from ...phase3e import assess
from ..pipeline import wire,write,signature,require
from ..scripts.restore import ROOT,digest
from ..scripts import paired
from ..scale import engine as sc

HERE=Path(__file__).resolve().parent
OUT=HERE/"new32"
LOCK=HERE/"additional.lock.json"


def new_streams():
    official=set(config.lock.seeds()["prospective"])|{124,125}
    for shape in sc.SHAPES:official.update(map(int,sc.manifest(shape)))
    earlier=config.read(config.LOCK)["protocol"]["enrollment"]["ordered"]
    used=official|{x["seed"] for x in earlier}
    legs={a for seed in used for a in config.seed_streams(seed).values()}
    skipped=[]
    jobs=[]
    seed=71000
    while len(jobs)<32:
        seed+=1
        streams=config.seed_streams(seed)
        if seed in used or len(set(streams.values()))!=4 or legs.intersection(streams.values()):
            skipped.append(seed)
            continue
        legs.update(streams.values())
        used.add(seed)
        jobs.append(dict(seed=seed,shape="4-64",derived=streams))
    return dict(ordered=jobs,skipped=skipped)


def plan():
    require(digest(config.LOCK)=="49f8b9f840d29ad973b19faf17292a426879d81b78ac7a59df9bb42db12fee47","main snapshot")
    master=config.read(config.LOCK)["protocol"]
    for name,key in master["sources"].items():require(digest(ROOT/name)==key,"prior source drift "+name)
    files=study.FILES+("SUPPLEMENT.md","supplement.py","summary.py","audit.py","checks.json",
                       "review/GENERAL.md","review/PRIVATE_FAMILY.md","referee/policy.py")
    return dict(code={f:digest(HERE/f) for f in files},main=digest(config.LOCK),queue=new_streams(),
                guard_source=preserved.plan()["files"],guard_report=digest(ROOT/"guard"/"aggregate.py"),
                guard_check=digest(ROOT/"guard/review/checks.json"),
                ordinal={x:digest(ROOT/"distribution"/x) for x in ("__init__.py","ranks.py","ORDER.md")},
                seed=202612223,resamples=10000,primary="8x8",comparison=["Symbol","Boolean"],
                shape=[[8,8],[3,5]],cpu=12,workers=1)


def verify():
    p=plan()
    require(config.read(LOCK)["protocol"]==p,"supplement drift")
    return p


def start():
    require(not OUT.exists() and not LOCK.exists(),"existing supplement")
    spec=plan()
    config.put(LOCK,dict(utc=config.now(),protocol=spec))
    verify()
    print("frozen",digest(LOCK),spec["queue"]["skipped"])


def first(tr,row,folder):
    meta=dict(entry=row,attempt=1,configuration=training.specification(tr),created=config.now(),lock=digest(LOCK))
    config.put(folder/"attempt.json",meta)
    a,b=training.draw(tr,row)
    memory=BytesIO()
    np.savez_compressed(memory,train=a.astype("uint8"),test=b.astype("uint8"))
    write(folder/"inputs.npz",memory.getvalue())
    summary,raw,history=tr.train_one(row["seed"])
    write(folder/"model.npz",raw)
    write(folder/"train.csv",history)
    rec=dict(summary,entry=row,weights=signature(config.decode_weight(raw,"4-64")),
             inputs_hash=digest(folder/"inputs.npz"),model_hash=sha256(raw).hexdigest(),
             history=digest(folder/"train.csv"),attempt_hash=digest(folder/"attempt.json"),closed=config.now())
    config.put(folder/"training.json",rec)
    return rec


def loader(folder,record):
    def load():
        raw=(folder/"model.npz").read_bytes()
        check=sha256(raw).hexdigest()
        require(check==record["model_hash"],"bad model")
        w=config.decode_weight(raw,"4-64")
        require(signature(w)==record["weights"],"weight signature")
        return w,check
    return load


def verify_training(tr,row,folder):
    record=config.read(folder/"training.json")
    require(config.read(folder/"attempt.json")["lock"]==digest(LOCK) and
            record["attempt_hash"]==digest(folder/"attempt.json") and record["entry"]==row and
            record["history"]==digest(folder/"train.csv") and record["inputs_hash"]==digest(folder/"inputs.npz"),
            "training record")
    with np.load(folder/"inputs.npz",allow_pickle=False) as data:
        for key,draw in zip(["train","test"],training.draw(tr,row),strict=True):
            require(np.array_equal(data[key],draw) and tr.sha(draw.tobytes())==record[key+"_tensor_sha256"],
                    "input replay")
    return loader(folder,record)


def test(lib,kernel,direct,old_lib,rank_lib,load,folder,seed):
    proof_dir=folder/"deployment"
    old=folder/"guard"
    study.create(lib,kernel,load,proof_dir)
    order.solve(rank_lib,load,folder/"ranks")
    expected=preserved.create(old_lib,load,old,seed)
    accepted,residual=preserved.replay(old_lib,load,old)
    verify_policy(lib,kernel,load,proof_dir,folder/"permissions.json")
    # No labels and no pre-computed signed atoms are supplied to the policy.
    through=config.now()
    report,model,proof,nonpositive=packet.cycle(kernel,load,folder/"complement.gz",extra=True,extract=packet.materialize)
    config.put(folder/"complement.json",report)
    baseline=f0.scan(direct,load()[0],strict_only=False)
    actual=baseline.pop("failed")
    low=baseline.pop("low")
    order.verify_short(folder/"ranks",actual)
    require(np.array_equal(nonpositive,actual) and report["verified"]["ties"]==baseline["target_ties"],
            "strict F0 difference")
    config.put(folder/"oracle.json",dict(summary=baseline,digest=sha256(actual).hexdigest(),
                                         low=sha256(low).hexdigest(),allow_after=through))
    preserved.after(old,accepted,residual,actual)
    w=load()[0]
    roots,ev,stats=native.bulk(w,old_lib)
    require(signature(roots)==expected["header"]["root"],"legacy residual root disagreement")
    decisions={key:preserved.unpack(old/(key+"_vanilla.gz"))["ledger"] for key in preserved.B}
    check=assess.assess(w,roots,decisions,actual,low)
    for tag in preserved.B:
        require(check["policies"][tag]["levels"][-1]["half_total"]==
                stats["certified"]+len(accepted[tag+"_vanilla"]),"reference H replay")
    config.gzput(old/"exact_audit.json.gz",check)
    result=study.check(lib,kernel,load,proof_dir,proof,actual)
    require(result["full_nonpositive"]==sha256(actual).hexdigest(),"labels")
    rec=dict(completed=config.now(),files={f.relative_to(folder).as_posix():digest(f)
             for f in folder.rglob("*") if f.is_file()})
    config.put(folder/"closed.json",rec)


def verify_policy(lib,kernel,load,proof_dir,out):
    tick=perf_counter()
    w,_=load()
    model=deploy.f.prepare(kernel,w)
    meta={}
    for shape in deploy.SHAPES:
        title="%dx%d"%shape
        root,table,locations=deploy.tile_data(lib,model,shape)
        meta[title]=policy.verify(proof_dir/title,root,table,locations,weight_sha256=signature(w))
    if out.exists():
        require(config.read(out)["reports"]==meta,"policy recheck discrepancy")
    else:
        config.put(out,dict(reports=meta,elapsed=perf_counter()-tick,algorithm=digest(HERE/"referee/policy.py")))
    return digest(out)


def run(audit):
    require(sys.flags.dont_write_bytecode and __debug__,"python -B")
    spec=verify()
    psutil.Process().cpu_affinity([spec["cpu"]])
    tr=training.original()
    items=[]
    with deploy.build() as (lib,kernel,meta),f0.build() as direct,native.build() as old_lib,order.choice.kernel() as rank_lib:
        if not (OUT/"build.json").exists():
            config.put(OUT/"build.json",dict(certificate=meta,oracle=direct.build_info,
                         legacy=old_lib.build_info,orders=rank_lib.meta))
        for row in spec["queue"]["ordered"]:
            folder=OUT/str(row["seed"])
            if (folder/"closed.json").is_file():
                rec=config.read(folder/"closed.json")
                require(all(digest(folder/f)==key for f,key in rec["files"].items()),"changed artifact")
                load=verify_training(tr,row,folder)
                verify_policy(lib,kernel,load,folder/"deployment",folder/"permissions.json")
            else:
                require(not audit and not folder.exists(),"partial first attempt or missing data")
                try:
                    first(tr,row,folder)
                    load=verify_training(tr,row,folder)
                    test(lib,kernel,direct,old_lib,rank_lib,load,folder,row["seed"])
                except BaseException:
                    config.put(folder/"failed.json",dict(utc=config.now(),note=traceback.format_exc()))
                    raise
            items.append([row["seed"],digest(folder/"closed.json")])
            print("OK",row["seed"],flush=True)
    verify()
    path=OUT/"inventory.json"
    if not path.exists():config.put(path,items)
    else:require(config.read(path)==items,"inventory drift")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--create",action="store_true")
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--run",action="store_true")
    cfg=parser.parse_args()
    if cfg.create:start()
    elif cfg.run or cfg.audit:run(cfg.audit)
    else:print("verified",len(verify()["queue"]["ordered"]))
