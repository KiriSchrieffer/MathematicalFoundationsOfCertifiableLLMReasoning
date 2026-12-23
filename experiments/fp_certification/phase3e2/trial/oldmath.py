"""Confirm the original four partitions, fixed signal tree and held-out controls separately."""
from collections import Counter
from hashlib import sha256
from time import perf_counter
from itertools import product
import gc
import numpy as np
from .config import put,read,require,wire,gzput,gzread,digest,signature
from .. import pipeline as P,accelerated as native
from ..numerics import prospective as pre,isolation_audit as iso
from ..verification.census import audit_cells,ids
from ...phase3c import arithmetic as fp
from ...phase3d2 import experiment,half,fresh
from ...phase3e import assess,mechanism


def order(seed):
    return np.random.Generator(np.random.PCG64([20261222,72,seed])).permutation(
        ["reference","optimized","frontier"]).tolist()


def measure(loader,seed,path):
    path.mkdir()
    w,key=loader()
    h=signature(w)
    results={}
    at=perf_counter()
    with native.build() as lib:
        predicted=pre.run(w,lib,path/"pre_f4")
    results["pre_f4"]=predicted
    results["pre_f4_s"]=perf_counter()-at
    put(path/"first.json",predicted)
    # Hash-pinned forecasts are already durable before the first joint bound.
    names=order(seed)
    for name in names:
        results[name]=P.cold(loader,path/(name+".gz"),name)
    primary=results["reference"]
    require(results["optimized"]["raw_sha256"]==primary["raw_sha256"] and
            all(results[name]["header"]==primary["header"] and results[name]["source"]==key for name in names)
            and primary["header"]["weights"]==h,"identity across solvers")
    signal=P.load_packet(path/"optimized.gz")["ledger"]
    before=perf_counter()
    fp.exp_neg.cache_clear()
    with native.build() as lib:
        repeated=pre.run(w,lib,path/"pre_f4",replay=True)
        require(repeated==predicted,"pre-F4 replay changed")
        roots,ev,stats=native.bulk(w,lib)
        start,edge,signal_cost,rev=native.local_cells(roots,ev)
        require(signature(roots)==primary["header"]["root"] and stats["certified"]==primary["header"]["accepted"],
                "residual drift")
        roots_body=dict(roots=roots,weights=h)
        gzput(path/"basis.gz",roots_body)
        middle,cost=experiment.evaluate(start,edge,signal_cost,half.Bound(w),"middle")
        gzput(path/"middle.gz",middle)
        levels=fresh.count(middle["records"],stats["certified"])
        results["middle"]=dict(digest=signature(middle),cost=cost,levels=levels)
        audited,info=experiment.evaluate(start,edge,signal_cost,half.Bound(w),"signal")
        require(wire(audited)==wire(signal),"independently rebuilt signal control")
        results["signal_replay"]=info
        results["geometry_s"]=perf_counter()-before
        tic=perf_counter()
        from ..capacity import confirm
        capacity=confirm.run(w,start,edge)
        gzput(path/"capacity.gz",capacity)
        results["capacity"]=dict(digest=signature(capacity),seconds=perf_counter()-tic)
    del audited,ev,roots,roots_body,start,edge,rev
    gc.collect()
    tic=perf_counter()
    local=iso.collect(w,signal)
    gzput(path/"controls.gz",local)
    results.update(trigger=dict(events=local["events"],scores=local["scores"],seconds=perf_counter()-tic),
                   elapsed_s=perf_counter()-at,order=names)
    results["files"]={f.relative_to(path).as_posix():digest(f) for f in path.rglob("*") if f.is_file()}
    put(path/"seal.json",results)
    return dict(seal=digest(path/"seal.json"),elapsed_s=perf_counter()-at)


def misses(w,start,signal,failed,strict,actual):
    left=set(i for z in start for i in ids(z[1]))
    wrong=set(failed.tolist())
    require(wrong<=left,"prior error")
    left.difference_update(wrong)
    for r in signal["records"]:
        if r[4]:left.difference_update(ids(r[2]))
    require(len(left)==strict-actual,"old missed membership")
    info={}
    if left:
        for i,r in enumerate(signal["records"]):
            if r[4] or (r[5]>1 and r[1]<4):continue
            domain=set(ids(r[2]))
            for point in left&domain:
                mixed=bool(domain&wrong)
                cause="mixed" if mixed else ("pure_single" if len(domain)==1 else "pure_multi")
                x=[(point>>(6*j))&63 for j in range(3,-1,-1)]
                y=fp.forward(w,x)
                target=max(x)
                j=max((a for a in range(64) if a!=target),key=y.__getitem__)
                gap=y[target]-y[j]
                require(gap>0,"wrong prior margin")
                info[str(point)]=dict(terminal=i,root=r[0],depth=r[1],cause=cause,new_target=target,
                                  competitor=j,margin_units149=gap,axes=r[2],fail_under_root=len(domain&wrong))
    require(len(info)==len(left),"unattributed correct miss")
    return left,info


def audit(loader,path,seal,failed,low):
    started=perf_counter()
    w,archive=loader()
    require(digest(path/"seal.json")==seal["seal"],"seal")
    before=read(path/"seal.json")
    for name,h in before["files"].items():require(digest(path/name)==h,"changed "+name)
    old=gzread(path/"basis.gz")
    require(old["weights"]==signature(w) and archive==before["reference"]["source"],"wrong model")
    signal=P.load_packet(path/"optimized.gz")["ledger"]
    middle=gzread(path/"middle.gz")
    masks=before["reference"]["header"]
    require(signature(middle)==before["middle"]["digest"] and signature(old["roots"])==masks["root"],
            "proof drift")
    # Replicate the published assessment only after the blind trees and F0 were written.
    old_assessment=assess.assess(w,old["roots"],dict(middle=middle,signal=signal),failed,low)
    gzput(path/"assessment.json.gz",old_assessment)
    a=old_assessment["policies"]
    levels=a["signal"]["levels"][-1]
    for policy,prior in (("signal",before["reference"]["verified"]["history"]),("middle",before["middle"]["levels"])):
        for entry,reference in zip(a[policy]["levels"],prior,strict=True):
            require((entry["base_total"],entry["half_total"])==tuple(reference[-2:]),"coverage tally")
    local=gzread(path/"controls.gz")
    tested=iso.check_examples(w,signal,local) if local["cells"] else 0
    require(levels["gain"]==local["scores"].get("H",{}).get("net",0),"H control mismatch")
    with native.build() as lib:state=P.stage(w,lib)
    packet=P.load_packet(path/"frontier.gz")
    verified=P.replay(w,state,packet,"frontier-dual-adaptive")
    require(verified==before["frontier"]["verified"],"frontier replay")
    missing,details=misses(w,state[1],signal,failed,old_assessment["strict"],levels["half_total"])
    check=audit_cells(w,state,packet,failed,low,verified["claimed"],verified["ceiling"],missing)
    require(len(check["old_recovery"])==len(missing),"recovery census")
    for member,desc in check["old_recovery"].items():
        details[str(member)]["frontier"]=desc
    gzput(path/"recovery.json.gz",dict(check=check,info=details))
    del state,packet
    ge=mechanism.run(w,masks["mask"],failed,low_ids=low)
    gzput(path/"mechanism.json.gz",ge)
    for flag,filename in (("F3","pre_f4.json.gz"),("F4","paired_f4.json.gz")):
        file=gzread(path/"pre_f4"/filename)
        for tag,stats in file["parts"].items():
            leg=ge["partitions"][tag]["methods"][flag]
            require(stats["matrix_sha256"]==leg["matrix_sha256"] and stats["passing_inputs"]==leg["inputs"],
                    "mechanism does not agree with prospective control")
    counts=Counter(v["cause"] for v in details.values())
    recovered=Counter(v["frontier"][1] for v in details.values())
    return dict(prior=old_assessment["prior"],signal_H=levels["half_total"],signal_F4=levels["base_total"],
        middle_H=a["middle"]["levels"][-1]["half_total"],middle_F4=a["middle"]["levels"][-1]["base_total"],
        frontier=verified["claimed"],ceiling=verified["ceiling"],false_accept=check["false_accept"],
        false_reject=check["false_reject"],missed=check["not_covered_correct"],
        missed_before=dict(counts),recovery=dict(recovered),controls_visited=tested,
        pre_f4=before["pre_f4"],mechanism_s=ge["seconds"],elapsed_s=perf_counter()-started)
