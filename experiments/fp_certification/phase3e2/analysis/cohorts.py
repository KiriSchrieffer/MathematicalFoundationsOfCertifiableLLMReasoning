"""Reconcile model IDs and sample grids across all eight separately allocated arms.

Reads every archived set of training tokens as int64, never retrains.
"""
from ..trial.config import ROOT,OUT,seed_streams,require,digest,signature,decode_weight,read,write,wire
from ..scripts.rollup import csv_bytes
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import argparse
import psutil
import numpy as np

ROOTS=(
 ("main","configs/PROSPECTIVE.lock.json","protocol.enrollment.ordered","results/confirm_v1/training",208),
 ("access","information/additional.lock.json","protocol.queue.ordered","information/new32",32),
 ("numerical","rounding/registered.json","program.allocation.ordered","rounding/test5",32),
 ("stability","perturb/frozen.json","protocol.extra.seeds","perturb/extra",32),
 ("suffix","residue/registered.json","policy.training.ordered","residue/test",64),
 ("online_correction","pairing/registered.json","program.queue","pairing/restored",32),
 ("online_validation","pairing/corrected.lock.json","content.validation","pairing/validation",32),
 ("online_weighted","weighted_trial/registered.json","program.entries","weighted_trial/validation",16))
FIELDS=("sha","canonical","init_sha256","train_tensor_sha256","test_tensor_sha256")


def truth(name,p,sh,seed,canonical):
    k,v=map(int,sh.split("-"))
    if name=="main":
        q=OUT/"proof"/sh/str(seed)
        audits=read(q/"audit.json")
        require(read(q/"status.json")["status"]=="passed" and audits["weights"]==canonical,"invalid main")
        if k>5:
            require("truth" not in audits,"unexpected exhaustive claim")
            return None
        t=audits["truth"]
        hold=read(OUT/"timing"/sh/str(seed)/"closed.json")
        if k==4:
            fail=np.load(q/"fail.npy",allow_pickle=False)
        else:
            from io import BytesIO
            import gzip
            data=gzip.decompress((q/"failed.npy.gz").read_bytes())
            fail=np.load(BytesIO(data),allow_pickle=False)
            require(sha256(fail).hexdigest()==read(q/"truth.json")["archive"]["raw"],"five-place archive")
        require(sha256(fail).hexdigest()==hold["ids"] and len(fail)==t["failed"],"unmatched IDs")
    elif name=="access":t=read(p/"oracle.json")["summary"]
    elif name=="stability":
        d=read(p/"full.json")
        t=d["summary"]
        require(t["domain"]-t["strict"]==d["errors"],"nominal drift")
        for x in read(p/"evidence.json")["radii"].values():
            require(x["data"]["hist"][0]==d["errors"] and x["data"]["id_sha256"]==d["signature"],"radius zero")
    elif name.startswith("online"):
        u=read(p/"truth.json")
        t=u["full"]
        require(not any(z["actual_false_accept"] for z in u["checks"].values()),"invalid member")
        require(sha256(np.load(p/"failure_ids.npy",allow_pickle=False)).hexdigest()==u["failed"],"scope failures")
    else:t=read(p/"truth.json")
    n=t["domain"]
    pos,w,tie=t["strict"],t.get("strict_wrong",t.get("wrong")),t["target_ties"]
    require(n==v**k==pos+w+tie and min(pos,w,tie)>=0,"nominal total")
    if name in ("numerical","access","suffix"):
        base=read(p/("complement.json" if name=="access" else "sparse.json"))["verified"]
        require(base["proved"]==pos and base["ties"]==tie,"fast closure")
    return [n,pos,w,tie]


def execute(spot):
    rows=[]
    all_cases=[]
    seen=set()
    ledger={}
    for name,lock,branch,root,size in ROOTS:
        level=read(ROOT/lock)
        reg=level["utc"]
        for step in branch.split("."):level=level[step]
        require(len(level)==size,"unassigned case")
        for e in level:
            seed=e["seed"]
            streams=set(e["derived"].values())
            require(seed_streams(seed)==e["derived"] and len(streams)==4 and not streams.intersection(seen),"stream")
            seen.update(streams)
            all_cases.append(seed)
        ledger[name]=dict(freeze=reg,root_sha256=digest(ROOT/lock),allocated=len(level))
        if spot:level=[level[0]]
        for e in level:
            sh=e["shape"]
            k,v=map(int,sh.split("-"))
            seed=e["seed"]
            p=ROOT/root
            if name in ("main","stability"):p=p/sh
            p=p/str(seed)
            item=read(p/"training.json")
            training=item.get("record",item)
            attempt=read(p/("start.json" if name=="numerical" else "attempt.json"))
            if name=="online_correction" and attempt["original"]:
                source=ROOT/"pairing"/"new32"/str(seed)
                for field in ("model.npz","inputs.npz","training.json","train.csv"):
                    require(digest(p/field)==digest(source/field),"changed old training")
                attempt=read(source/"attempt.json")
            when=next(attempt[u] for u in ["started","created","time","utc","start"] if u in attempt)
            require(attempt["entry"]==e and attempt.get("number",attempt.get("attempt"))==1 and
                    datetime.fromisoformat(reg)<datetime.fromisoformat(when),"prior training")
            require(all(training[t+"_seed"]==x for t,x in e["derived"].items()),"wrong random source")
            if not name=="main":require((p/"closed.json").is_file(),"trial not closed")
            data=(p/"model.npz").read_bytes()
            archive=sha256(data).hexdigest()
            ident=signature(decode_weight(data,sh))
            require(archive==item.get("archive",item.get("sha256",item.get("model_hash"))) and
                 ident==item.get("signature",item.get("canonical",item.get("weights"))),"weight receipt")
            table=p/("steps.csv" if name=="numerical" else "train.csv")
            require(len(table.read_bytes().splitlines())==3001 and
                 digest(table)==next(item[u] for u in ("ledger","table","log_sha256","history") if u in item),
                 "training steps")
            src=p/"inputs.npz"
            require(digest(src)==next(item[u] for u in ("training","inputs","inputs_sha256","inputs_hash") if u in item),
                    "changed input")
            with np.load(src,allow_pickle=False) as mats:
                for label,n in (("train",384000),("test",1024)):
                    t=mats[label]
                    require(t.shape==(n,k) and t.dtype==np.uint8 and int(t.max())<v and
                             sha256(t.astype("<i8")).hexdigest()==training[label+"_tensor_sha256"],"input tensor")
            quantities=truth(name,p,sh,seed,ident)
            domain,pos,w,tie=quantities or (None,None,None,None)
            rows.append(dict(arm=name,seed=seed,shape=sh,started=when,sha=archive,canonical=ident,
                       **{label:training[label] for label in FIELDS[2:]},full_reference=bool(quantities),
                       reference_domain=domain,strict_positive=pos,strict_negative=w,top_target_ties=tie))
        ledger[name]["checked"]=len(level)
    require(len(set(all_cases))==len(all_cases)==448 and len(seen)==4*len(all_cases),"overlap")
    for key in FIELDS:require(len({r[key] for r in rows})==len(rows),"duplicate "+key)
    figures={}
    for name in sorted(set(r["shape"] for r in rows)):
        matches=[r for r in rows if r["shape"]==name]
        figures[name]=dict(models=len(matches),full_references=sum(r["full_reference"] for r in matches),
                  domain=sum(r["reference_domain"] or 0 for r in matches))
    return rows,dict(arms=ledger,shapes=figures,models=len(all_cases),streams=len(seen),
              checked=len(rows),unique_models=len({r["canonical"] for r in rows}),
              reference_pairs=sum(r["reference_domain"] or 0 for r in rows),
              note="Domain and ID ledger only. The arms do not constitute one statistical trial.")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--spot",action="store_true")
    ap.add_argument("--save",action="store_true")
    a=ap.parse_args()
    psutil.Process().cpu_affinity([13])
    rows,s=execute(a.spot)
    if not a.spot:
        for n,doc in (("cohorts.json",wire(s)),("cohorts.csv",csv_bytes(rows))):
            p=Path(__file__).with_name(n)
            if a.save:write(p,doc)
            else:require(p.read_bytes()==doc,"ledger drift")
    print(s["shapes"],s["unique_models"],s["reference_pairs"])
