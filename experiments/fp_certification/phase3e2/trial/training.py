"""One first attempt per precommitted stream. Only the length and vocabulary vary."""
from .config import (GROSS,OUT,OLD,TRAIN,SIZES,parts,background,folder,now,put,read,wire,
                     require,write,digest,signature,decode_weight,queue)
import argparse
import os,sys,time
from io import BytesIO
from types import FunctionType,SimpleNamespace
from pathlib import Path
from hashlib import sha256
import numpy as np
import platform
import subprocess
import traceback
from ..heterogeneity import model as forecast


def original():
    from ...phase3e import train as legacy
    tr=legacy.preflight()[2]
    require(Path(tr.__file__).resolve()==GROSS/"scripts"/"train.py","trainer module")
    return tr


def shaped(original_module,shape):
    if shape=="4-64":return original_module
    k,v,d=parts(shape)
    # A copy of the namespace: all definitions and hyperparameters are
    # unmodified, and original_module is not mutated even in memory.
    env=dict(original_module.__dict__)
    shapes=dict(original_module.SHAPES)
    shapes.update(E=(v,d),P=(k,d),U=(d,v))
    arch=dict(original_module.ARCH,n_ctx=k,d_vocab=v,d_vocab_out=v)
    env.update(SHAPES=shapes,LENGTH=k,VOCAB=v,ARCH=arch)
    for name in ("initialize","draw","train_one"):
        fn=env[name]
        require(fn.__closure__ is None and not fn.__kwdefaults__,"unexpected training definition")
        env[name]=FunctionType(fn.__code__,env,name,fn.__defaults__)
    return SimpleNamespace(**env)


def specification(tr):
    return dict(train_source=digest(GROSS/"scripts"/"train.py"),seed_source=digest(GROSS/"scripts"/"extract.py"),
                driver=digest(Path(__file__)),architecture=tr.ARCH,hyper=tr.HYPER,order=list(tr.SHAPES),
                steps=tr.STEPS,batch=tr.BATCH,std=tr.STD,torch=str(tr.torch.__version__),
                numpy=np.__version__,python=platform.python_version(),threads=1,
                device="cpu",dtype="float32",deterministic=True,optimizer="AdamW")


def draw(tr,row):
    d=row["derived"]
    seed=row["seed"]
    require((tr.reseed(seed,"dataset_seed"),tr.reseed(seed,"model"),tr.reseed(d["dataset"],"train"),
             tr.reseed(d["dataset"],"test"))==(d["dataset"],d["model"],d["train"],d["test"]),"stream identity")
    a=tr.draw(d["train"],tr.STEPS*tr.BATCH).numpy()
    b=tr.draw(d["test"],1024).numpy()
    for x,n in ((a,tr.STEPS*tr.BATCH),(b,1024)):
        require(x.dtype==np.int64 and x.shape==(n,tr.LENGTH) and 0<=x.min()<=x.max()<tr.VOCAB,
                "training token range")
    return a,b


def audit(tr,row,base,record,forecast_again=False):
    require(record["entry"]==row and record["attempt"]==1 and
            record["attempt_sha256"]==digest(base/"attempt.json"),"attempt binding")
    claim=read(base/"attempt.json")
    require(claim["configuration"]==specification(tr) and claim["entry"]==row,"configuration drift")
    for filename,field in [("model.npz","sha256"),("inputs.npz","inputs_sha256"),("train.csv","log_sha256")]:
        require(digest(base/filename)==record[field],"training file changed")
    for k,v in row["derived"].items():
        require(record[k+"_seed"]==v,"derived seed")
    with np.load(base/"model.npz",allow_pickle=False) as model:
        require(model.files==list(tr.SHAPES),"weight order")
        for k,shape in tr.SHAPES.items():
            a=model[k]
            require(a.shape==shape and a.dtype.str=="<f4" and np.isfinite(a).all(),"bad model")
            require(tr.sha(a.tobytes())==record["matrix_sha256"][k],"matrix checksum")
    lines=(base/"train.csv").read_text("ascii").splitlines()
    require(len(lines)==3001 and lines[0]=="step,pre_update_loss,pre_update_correct,total","training log")
    for i,z in enumerate(lines[1:],1):
        n,loss,a,b=z.split(",")
        require(int(n)==i and np.isfinite(float(loss)) and int(b)==tr.BATCH and 0<=int(a)<=int(b),"invalid step")
    with np.load(base/"inputs.npz",allow_pickle=False) as inputs:
        for tag,expected in zip(("train","test"),draw(tr,row),strict=True):
            x=inputs[tag]
            require(x.dtype==np.uint8 and np.array_equal(x,expected) and
                    tr.sha(x.astype("<i8").tobytes())==record[tag+"_tensor_sha256"],"draw mismatch")
    w=decode_weight((base/"model.npz").read_bytes(),row["shape"])
    require(signature(w)==record["weights"],"canonical weight payload")
    if row["shape"]=="4-64":
        p=read(base/"prediction.json")
        require(p["weights"]==signature(w) and record["prediction_sha256"]==digest(base/"prediction.json"),
                "pre-prediction identity")
        if forecast_again:require(wire(forecast.predict(w))==wire(p),"prediction replay")


def attempt(tr,row):
    base=folder(TRAIN,row)
    if (base/"attempt.json").exists():
        require((base/"training.json").is_file(),"unclosed first training attempt")
        record=read(base/"training.json")
        if record["status"]=="success":audit(tr,row,base,record)
        return record["status"]
    base.mkdir(parents=True,exist_ok=True)
    require(not list(base.iterdir()),"existing weight folder")
    first=dict(entry=row,started=now(),attempt=1,configuration=specification(tr),process=os.getpid())
    put(base/"attempt.json",first)
    record=dict(entry=row,started=first["started"],attempt=1,attempt_sha256=digest(base/"attempt.json"))
    try:
        a,b=draw(tr,row)
        buf=BytesIO()
        np.savez_compressed(buf,train=a.astype(np.uint8),test=b.astype(np.uint8))
        write(base/"inputs.npz",buf.getvalue())
        record["inputs_sha256"]=digest(base/"inputs.npz")
        info,model,log=tr.train_one(row["seed"])
        write(base/"model.npz",model)
        write(base/"train.csv",log)
        w=decode_weight(model,row["shape"])
        if row["shape"]=="4-64":
            # No history, integer outcomes, membership or other methods are
            # available to the trained predictor. Never refit these coefficients.
            tick=time.perf_counter()
            p=forecast.predict(w)
            put(base/"prediction.json",p)
            record.update(prediction_sha256=digest(base/"prediction.json"),forecast_time=now(),
                          forecast_s=time.perf_counter()-tick)
        with np.load(BytesIO(model),allow_pickle=False) as archive:
            matrices={n:tr.sha(archive[n].tobytes()) for n in archive.files}
        record.update(info,weights=signature(w),sha256=tr.sha(model),matrix_sha256=matrices,log_sha256=tr.sha(log))
        audit(tr,row,base,record)
        record["status"]="success"
    except Exception:
        record.update(status="failed",error=traceback.format_exc())
    record["ended"]=now()
    put(base/"training.json",record)
    return record["status"]


def shard(index,n,queue_rows,check_only):
    background()
    source=original()
    for row in queue_rows[index::n]:
        tr=shaped(source,row["shape"])
        base=folder(TRAIN,row)
        if check_only:
            record=read(base/"training.json")
            require(record["entry"]==row and record["attempt"]==1,"attempt status")
            status=record["status"]
            if status=="success":audit(tr,row,base,record,True)
        else:status=attempt(tr,row)
        print(row["shape"],row["seed"],status,flush=True)


def summarize(rows):
    results=[]
    sets={name:set() for name in ("sha256","weights","init_sha256","train_tensor_sha256","test_tensor_sha256")}
    for row in rows:
        base=folder(TRAIN,row)
        data=read(base/"training.json")
        require(data["entry"]==row and data["attempt"]==1,"entry binding")
        if data["status"]=="success":
            for name,items in sets.items():
                require(data[name] not in items,"duplicate "+name)
                items.add(data[name])
        results.append(dict(entry=row,status=data["status"],record=digest(base/"training.json"),
                            digest=data.get("sha256"),seconds=data.get("wall_s")))
    record=dict(records=results,successes=len(sets["sha256"]),failures=len(rows)-len(sets["sha256"]))
    dest=OUT/"training_summary.json"
    if not dest.exists():put(dest,record)
    else:require(record==read(dest),"training audit mismatch")
    print("TRAIN",record["successes"],record["failures"])


def run(n,rows,audit_only):
    background()
    base=OUT/"training_logs"
    base.mkdir(parents=True,exist_ok=True)
    live=[]
    stamp=str(time.time_ns())
    for j in range(n):
        log=base/f"{stamp}_{j}.log"
        args=[sys.executable,"-B","-m","experiments.fp_certification.phase3e2.trial.training",
              "--worker",str(j),"--workers",str(n)]
        if audit_only:args.append("--audit")
        with log.open("xb") as output:
            proc=subprocess.Popen(args,stdout=output,stderr=subprocess.STDOUT,
                creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
        live.append((proc,log))
        time.sleep(.2)
    errors=[]
    for proc,log in live:
        code=proc.wait()
        if code:errors.append((log.name,code))
    require(not errors,str(errors))
    summarize(rows)


def smoke():
    background()
    from ...phase3e import train as legacy
    tr=original()
    old=OLD/"results"/"prospective"/"50001"
    legacy.audit_seed(tr,old,read(old/"training.json"))
    for name,n in SIZES:
        current=shaped(tr,name)
        k,v,d=parts(name)
        require(current.train_one.__globals__["LENGTH"]==k and current.VOCAB==v and
                current.draw.__globals__["VOCAB"]==v and current.SHAPES["P"]==(k,d),"training setup")
        require(current.initialize.__globals__["SHAPES"]==current.SHAPES,"matrix layout")
        require(current.draw(123,3).shape==(3,k),"draw shape")
        print(name,n,current.SHAPES)
    print(queue()["skipped"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--worker",type=int)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--audit",action="store_true")
    opt=p.parse_args()
    if opt.smoke:smoke()
    else:
        from .freeze import verify
        rows=verify()["enrollment"]["ordered"]
        if opt.worker is None:
            run(opt.workers,rows,opt.audit)
            verify()
        else:shard(opt.worker,opt.workers,rows,opt.audit)
