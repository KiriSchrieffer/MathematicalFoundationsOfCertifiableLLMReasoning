"""Restricted P7 referee pass on the 96 closed length-four records.

No trial driver is imported. All data paths are resolved under the named
4-64 roots, except the frozen protocol, source and fit files.
"""
import os
for env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[env]="1"

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import gzip
from io import BytesIO
from itertools import product
import json
from math import prod
from pathlib import Path
from time import perf_counter
import numpy as np
import psutil
from .feature import independent,load,require,wire


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
HIST=ROOT/"heterogeneity"
TRIAL=ROOT/"results"/"confirm_v1"
TRAIN=TRIAL/"training"/"4-64"
PROOF=TRIAL/"proof"/"4-64"
LOCK="49f8b9f840d29ad973b19faf17292a426879d81b78ac7a59df9bb42db12fee47"
P7="73160cd7a69c849fe7758e3e808bce40ba01ea2cba9421cd572ee4a09ddf6a72"
PARAMS="5a4850bca0b7f2dd75670fb28f36b847fe31797635c451af4ef42d8ea9e75ebf"
D=64**4


def digest(data):
    return sha256(data).hexdigest()


def bound(path,stamp=None):
    data=path.read_bytes()
    require(stamp is None or digest(data)==stamp,("digest",str(path)))
    return data


def metadata():
    lock=json.loads(bound(ROOT/"configs"/"PROSPECTIVE.lock.json",LOCK))
    old=json.loads(bound(HIST/"freeze.json",P7))
    raw=bound(HIST/"params.json",PARAMS)
    require(old["parameters"]==PARAMS and wire(json.loads(raw))==raw,"canonical forecast parameters")
    first={}
    for name,value in old["sha256"].items():
        if name.startswith("../"):
            continue
        bound(HIST/name,value)
        first[name]=value
    second={}
    for name,value in lock["protocol"]["sources"].items():
        if name.startswith(("heterogeneity/","trial/")) or name=="configs/PROSPECTIVE.md":
            bound(ROOT/name,value)
            second[name]=value
    selected=[z for z in lock["protocol"]["enrollment"]["ordered"] if z["shape"]=="4-64"]
    require([z["seed"] for z in selected]==list(range(61001,61097)),"frozen enrollment")
    require([z["index"] for z in selected]==list(range(96)),"execution order")
    streams=[x for row in selected for x in row["derived"].values()]
    require(len(set(streams))==len(streams)==384,"derived random stream collision")
    return selected,dict(lock=LOCK,local_utc=lock["utc"],forecast_freeze=P7,params=PARAMS,
                         p7_checked=first,prospective_checked=second)


def input_ids(raw):
    values=np.load(BytesIO(raw),allow_pickle=False)
    require(values.dtype.str=="<u4" and values.ndim==1 and np.all(values[1:]>values[:-1])
            and (not len(values) or int(values[-1])<D),"ID set")
    return values


def enumerate_ids(axes):
    for a,b,c,q in product(*axes):
        yield ((a*64+b)*64+c)*64+q


def streaming_records(raw):
    # Avoid materializing several hundred thousand nodes at once.
    decoder=json.JSONDecoder()
    text=raw.decode("ascii")
    token='"records":['
    require(text.count(token)==1,"one tree")
    pos=text.index(token)+len(token)
    while text[pos]!="]":
        record,pos=decoder.raw_decode(text,pos)
        yield record
        if text[pos]==",":
            pos+=1


def tree(compressed,sha,marks,policy,front=None):
    raw=gzip.decompress(compressed)
    require(digest(raw)==sha,"tree data")
    signal=policy=="signal"
    root_bit=2 if signal else 4
    final_bit=8 if signal else 16
    f4=half=nodes=roots=volume=last_mass=0
    depth=0
    frontier_count=frontier_reject=unknown=0
    current,nxt=[],[]
    position=0
    for record in streaming_records(raw):
        root,d,axes,base,h,n,margin,gate=record
        if d!=depth:
            require(d==depth+1 and d<=4 and (depth==0 or position==len(current)),"levels")
            current,nxt=nxt,[]
            position=0
            depth=d
        require(n==prod(map(len,axes))>0 and len(axes)==4 and len(axes[-1])==1 and
                all(0<=min(a)<=max(a)<64 and len(set(a))==len(a) for a in axes),"region syntax")
        require(base==int(margin>=16) and 0<=base<=h<=1,"F4/H relation")
        if not d:
            parent_pass=False
            for uid in enumerate_ids(axes):
                require(not marks[uid]&root_bit,"overlap at depth zero")
                marks[uid]|=root_bit
            volume+=n
            if front is not None:
                tag=front[roots]
                if type(tag) is int:
                    claims=[(axes,tag)]
                else:
                    claims=[]
                    for leaf in tag:
                        masks,decision=leaf[:2]
                        subset=[[t for t in opts if mask>>t&1] for opts,mask in zip(axes[:3],masks,strict=True)]
                        require(all(len(a)==b.bit_count()>0 for a,b in zip(subset,masks)),"frontier subset")
                        claims.append(([*subset,axes[3]],decision))
                total=0
                for opts,role in claims:
                    win=role in (0,"H","N")
                    loss=(type(role) is int and role<0) or role=="reverse"
                    require(win or loss or role=="?","unknown terminal method")
                    for uid in enumerate_ids(opts):
                        require(not marks[uid]&32,"frontier duplicate")
                        marks[uid]|=32
                        wrong=bool(marks[uid]&1)
                        require(not ((win and wrong) or (loss and not wrong)),"invalid classification")
                        total+=1
                        frontier_count+=int(win)
                        frontier_reject+=int(loss)
                        unknown+=int(role=="?")
                require(total==n,"incomplete root")
            roots+=1
        else:
            require(position<len(current) and root==current[position][0],"tree branch")
            parent_pass=current[position][1]
        accepted=bool(parent_pass or h)
        if n>1 and d<4 and not base:
            nxt.extend(((root,accepted),(root,accepted)))
        else:
            f4+=n*base
            half+=n*int(accepted)
            last_mass+=n
            for uid in enumerate_ids(axes):
                require(marks[uid]&root_bit and not marks[uid]&final_bit,"leaf partition")
                require(not (accepted and marks[uid]&1),"incorrect accepted item")
                marks[uid]|=final_bit
        nodes+=1
        position+=1
    require(not nxt and (depth==0 or len(current)==position) and last_mass==volume,"tree size")
    return dict(f4=f4,h=half,roots=roots,nodes=nodes,volume=volume,frontier=frontier_count,
                negative=frontier_reject,uncertain=unknown)


def ledger(path,archive,signature,entry,forecast_hash,train_hash):
    status=json.loads(bound(path/"status.json"))
    require(status["entry"]==entry and status["status"]=="passed" and status["exit"]==0,"model closure")
    body=json.loads(bound(path/"audit.json",status["audit"]))
    keyed=lambda name:bound(path/name,body["digests"][name])
    require(not body["dry"] and body["entry"]==entry and body["weights"]==signature
            and body["archive"]==archive,"model identity")
    attempt=json.loads(keyed("attempt.json"))
    evidence=json.loads(keyed("evidence.json"))
    require(attempt["entry"]==entry and attempt["training"]==train_hash and attempt["attempt"]==1,
            "training-to-proof link")
    require(evidence["entry"]==entry and not evidence["dry"] and evidence["training"]==train_hash and
            evidence["weights"]==signature and evidence["archive"]==archive and
            evidence["prediction"]==forecast_hash and body["seal"]==body["digests"]["evidence.json"],"seal")
    truth=json.loads(keyed("truth.json"))
    bad=input_ids(keyed("fail.npy"))
    low=input_ids(keyed("low.npy"))
    require(truth["weight_sha256"]==signature and truth["fail_sha256"]==body["digests"]["fail.npy"]
            and truth["low_sha256"]==body["digests"]["low.npy"] and truth["total"]==D
            and truth["low_interval"]=="(0,1/100]" and truth["strict"]==D-len(bad)
            and truth["failed"]==len(bad) and truth["low"]==len(low),"F0 counts")
    require(truth["strict"]==body["truth"]["strict"]==body["ranks"]["full"]["strict"]
            and truth["low"]==body["truth"]["low"] and len(bad)==body["truth"]["failed"],"wrong truth")
    marks=bytearray(D)
    view=np.frombuffer(marks,np.uint8)
    view[bad]=1
    require(not view[low].any(),"overlap in truth files")
    previous=json.loads(keyed("original/seal.json"))
    assessment=json.loads(gzip.decompress(keyed("original/assessment.json.gz")))
    require(body["digests"]["original/seal.json"]==evidence["old"]["seal"] and
            previous["optimized"]["raw_sha256"]==previous["reference"]["raw_sha256"],"old proof")
    require(previous["reference"]["header"]==previous["optimized"]["header"]==
            previous["frontier"]["header"] and previous["optimized"]["header"]["weights"]==signature
            and assessment["weight_sha256"]==signature,"basis")
    fresh=gzip.decompress(keyed("original/frontier.gz"))
    require(digest(fresh)==previous["frontier"]["raw_sha256"],"frontier bytes")
    packet=json.loads(fresh)
    require(packet["header"]==previous["frontier"]["header"],"frontier lookup")
    signal=tree(keyed("original/optimized.gz"),previous["optimized"]["raw_sha256"],marks,
                "signal",packet["claims"])
    middle=tree(keyed("original/middle.gz"),previous["middle"]["digest"],marks,"middle")
    header=previous["reference"]["header"]
    require(signal["roots"]==middle["roots"]==header["cells"]==len(packet["claims"]) and
            signal["volume"]==middle["volume"]==header["remaining"] and
            np.all(view[bad]==63),"unaccounted failing input")
    # Across the two trees, every root atom must occur exactly once in both
    # terminal partitions and in the frontier. The only other color is F0.
    nonzero=np.count_nonzero(view)
    require(nonzero==header["remaining"],"different initial sets")
    prior=D-signal["volume"]
    values=dict(signal_H=prior+signal["h"],signal_F4=prior+signal["f4"],middle_H=prior+middle["h"],
                middle_F4=prior+middle["f4"],prior=prior,frontier=prior+signal["frontier"])
    methods=body["methods"]
    require(all(methods[name]==count for name,count in values.items()) and
            prior==assessment["prior"]==header["accepted"] and methods["false_accept"]==methods["false_reject"]==0,
            "ledger disagreement")
    for rule in ("middle","signal"):
        final=assessment["policies"][rule]["levels"][-1]
        require(final["depth"]==4 and final["base_total"]==values[rule+"_F4"]
                and final["half_total"]==values[rule+"_H"],"policy rollout")
    require(previous["frontier"]["verified"]["claimed"]==values["frontier"] and
            methods["ceiling"]==D-signal["negative"] and
            methods["ceiling"]-values["frontier"]==signal["uncertain"],"frontier bounds")
    gate=json.loads(keyed("sparse/gate.json"))
    require(gate["verified"]["proved"]==truth["strict"] and gate["header"]["weights"]==signature,
            "sparse check")
    times={method+"_"+stage:previous[method]["times"][stage] for method in ("frontier","optimized","reference")
           for stage in ("candidate","search","setup","total","compile_included")}
    times.update({"gate_"+name:gate["seconds"][name] for name in
                  ("candidate","total","search_generate","replay")})
    times.update(middle_eval=sum(r["elapsed"] for r in previous["middle"]["cost"]),
                 truth_total=truth["seconds"],truth_scan=truth["scan_s"])
    times["truth_status"]=truth["timing_breakdown"]["status"]
    times["truth_margin"]=truth["timing_breakdown"]["margins"]
    return dict(values=dict(values,strict=truth["strict"],failed=len(bad),low=len(low),
                            residual=D-prior,uncertain=signal["uncertain"]),
                timing=times,proof_start=attempt["utc"],begin=evidence["started"],
                seal=evidence["sealed"],end=body["completed"],status_time=status["utc"],
                audit_sha256=status["audit"],signal_nodes=signal["nodes"],middle_nodes=middle["nodes"])


def row(entry):
    seed=entry["seed"]
    root=TRAIN/str(seed)
    rec=bound(root/"training.json")
    record=json.loads(rec)
    raw=bound(root/"model.npz",record["sha256"])
    attempt=json.loads(bound(root/"attempt.json",record["attempt_sha256"]))
    require(record["status"]=="success" and record["attempt"]==attempt["attempt"]==1 and
            record["entry"]==entry==attempt["entry"] and record["seed"]==seed and
            record["started"]==attempt["started"],"training identity")
    require(attempt["configuration"]["driver"]==digest((ROOT/"trial"/"training.py").read_bytes())
            and attempt["configuration"]["steps"]==3000 and attempt["configuration"]["batch"]==128,
            "training rule")
    require(all(record[name+"_seed"]==v for name,v in entry["derived"].items()),"seed streams")
    for name,label in (("train.csv","log_sha256"),("inputs.npz","inputs_sha256")):
        bound(root/name,record[label])
    w,sig,signatures=load(raw)
    require(record["weights"]==sig and signatures==record["matrix_sha256"],"weight commitment")
    t=perf_counter()
    f,work=independent(w)
    elapsed=perf_counter()-t
    # Read sealed predictions only after obtaining the independent features.
    packet=json.loads(bound(root/"prediction.json",record["prediction_sha256"]))
    require(packet["weights"]==sig and packet["parameters"]==PARAMS and
            packet["version"]=="P7-directional-1" and digest(wire(packet))==record["prediction_sha256"],
            "forecast identity")
    require(packet["support"]==f,("independent features diverged",seed,f,packet["support"]))
    aux=ledger(PROOF/str(seed),record["sha256"],sig,entry,record["prediction_sha256"],digest(rec))
    order=[record["started"],record["forecast_time"],record["ended"],aux["proof_start"],aux["begin"],
           aux["seal"],aux["end"],aux["status_time"]]
    dates=[datetime.fromisoformat(x) for x in order]
    require(dates==sorted(dates),"per-model chronology")
    aux["timing"].update(formation=record["forecast_s"],reproduction=elapsed)
    return dict(seed=seed,forecast=packet,work=work,training_hash=digest(rec),
                prediction_hash=record["prediction_sha256"],training_started=record["started"],
                training_ended=record["ended"],prediction_time=record["forecast_time"],**aux)


def run():
    roster,links=metadata()
    result=[]
    for i,entry in enumerate(roster):
        item=row(entry)
        result.append(item)
        if i%12==11:
            memory=psutil.Process().memory_info()
            print(i+1,"models, peak bytes",getattr(memory,"peak_wset",memory.rss),flush=True)
            require(getattr(memory,"peak_wset",memory.rss)<512*1024**2,"memory cap")
    require(len({x["forecast"]["weights"] for x in result})==96,"duplicate weights")
    require(links["local_utc"]<min(x["training_started"] for x in result) and
            max(x["training_ended"] for x in result)<min(x["proof_start"] for x in result),
            "global chronology")
    summary={name:op(x[key] for x in result) for name,op,key in (
        ("first_training",min,"training_started"),("last_prediction",max,"prediction_time"),
        ("last_training",max,"training_ended"),("first_proof",min,"proof_start"),
        ("last_proof",max,"status_time"))}
    links.update(sources={p:digest((HERE/p).read_bytes()) for p in ("audit.py","feature.py")})
    return dict(links=links,chronology=summary,models=result)


if __name__=="__main__":
    psutil.Process().cpu_affinity([18])
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=run()
    path=HERE/"observations.json"
    if args.write:
        with path.open("x",encoding="utf8",newline="\n") as s:
            json.dump(result,s,indent=2,allow_nan=False)
            s.write("\n")
    original=json.loads(path.read_bytes())
    for dataset in (original,result):
        for record in dataset["models"]:
            record["timing"].pop("reproduction")
    require(original==result,"audit changed")
    print(result["chronology"])
