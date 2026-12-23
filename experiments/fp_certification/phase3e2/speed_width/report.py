"""Assemble verified certificate-vs-oracle timings and keep counts separate."""
import argparse
from collections import Counter
import csv
import json
from hashlib import sha256
from io import StringIO
from statistics import median

from . import audit, model, run
from ..pipeline import require


OUT=run.OUT
MEASURES=("inputs","active_total","all_rival_inputs","all_rival_classes","slices",
          "whole_pass","whole_reverse","reverse","reverse_groups","band","band_groups",
          "box_calls","box_splits","box_single","directions","win_inputs","lose_inputs","tie_inputs",
          "win_groups","lose_groups","tie_groups","win_singletons","lose_singletons","tie_singletons",
          "proved","refuted","ties")


def get_records():
    complete=json.loads((OUT/"complete.json").read_bytes())
    design=json.loads(audit.bound(OUT/"plan.json",complete["plan"]))
    require(design==run.design(),"design drift")
    machine=json.loads(audit.bound(OUT/"machine.json",complete["machine"]))
    oracle=json.loads(audit.bound(OUT/"oracle_build.json",complete["baseline"]))
    require(machine["cpu"]==design["cpu"]==6 and oracle["fma"] is False,"scope")
    post=json.loads((audit.INTEGER/"complete.json").read_bytes())
    require(post["primary"]==run.digest(OUT/"complete.json") and post["old"]==audit.ARCHIVE and
            post["driver"]==run.digest(audit.__file__),"post-check binding")
    replay={}
    front=integer_work=0
    for row in post["results"]:
        seed=row["seed"]
        check=json.loads(audit.bound(audit.INTEGER/str(seed)/"checked.json",row["digest"]))
        require(check["seed"]==seed and seed not in replay,"integer roster")
        front+=check["input_front_values"]
        integer_work+=check["transfer"]["integer_recomputed"]
        replay[seed]=check
    items=[]
    for position,(job,task) in enumerate(zip(complete["jobs"],design["jobs"],strict=True)):
        checked,paired,seal,ids=audit.post_inputs(job)
        require(paired["task"]==seal["task"]==task and checked["label"]==task["label"],"ordering")
        actor,ref=paired["measured"],paired["oracle"]
        flags=actor["produced"]
        cert=actor["verified"]
        secs=actor["seconds"]
        before=seal["packet"]
        sample=next(t for t in replay[task["seed"]]["checks"] if t["label"]==job["task"])
        n=task["v"]**4
        require(flags["inputs"]==cert["inputs"]==n and
                cert["proved"]==ref["strict"] and cert["refuted"]==ref["strict_wrong"]
                and cert["ties"]==ref["target_ties"] and ref["failed"]==len(ids) and
                all(flags[x]==cert[x] for x in ("reverse","band","proved","refuted","ties")) and
                all(before["verified"][x]==cert[x] for x in ("reverse","band","proved","refuted","ties")),
                "proof/oracle outcomes differ")
        require(checked["front"]["positive_zero_checks"]==(64+4*64)*(task["d"]-32)
                and checked["entire_peak"]<design["memory"],"padding or memory")
        require(sample["uniform"]==64 and len(sample["rows"])==67,"sample size")
        for i,_,_,gap in sample["rows"]:
            require((gap<=0)==bool(i in ids),"probe disagrees with full set")
        transfer=replay[task["seed"]]["transfer"]
        if task["v"]<64:
            branch=transfer["vocabulary"][str(task["v"])]
            require(branch["still_bad"]==len(ids) and branch["target_ties"]==ref["target_ties"]
                    and branch["retained_already_strict"]+branch["rescued"]==ref["strict"],"exact transfer")
        else:
            require(transfer["original_failures"]==len(ids),"reference size")
            branch=dict(eligible=len(ids),rescued=0)
        item=dict(order=position,seed=task["seed"],v=task["v"],d=task["d"],
             oracle_first=int(task["oracle_first"]),source=task["sha256"],
             weight=actor["header"]["weights"],strict_coverage=ref["strict"]/n,
             failed=len(ids),old_failures_in_domain=branch["eligible"],newly_strict=branch["rescued"],
             first_s=before["seconds"]["total"],proof_s=secs["total"],oracle_s=ref["total_s"],
             ratio=secs["total"]/ref["total_s"],proof_wins=int(secs["total"]<ref["total_s"]),
             proof_cpu_s=paired["proof_cpu"],oracle_cpu_s=ref["cpu_s"],
             proof_compile_s=secs["build_separate"],load_prepare_s=secs["load_prepare"],
             propose_s=secs["search_generate"],write_sync_s=secs["archive"],
             clear_rebuild_s=secs["clear_rebuild"],read_s=secs["reload"],
             replay_s=secs["replay"],id_s=secs["materialize"],
             proof_checks_s=secs["checking"],first_peak=checked["first_peak"],
             through_timing_peak=checked["measured_peak"],whole_worker_peak=checked["entire_peak"],
             oracle_load_s=ref["load_s"],oracle_loop_s=ref["timing"]["scan"],
             cold_certificate_bytes=actor["bytes"],raw_bytes=actor["uncompressed"],
             front_values=sum(checked["front"][x] for x in ("residual","scores","values")),
             zero_padding=checked["front"]["positive_zero_checks"],
             proof_groups=cert["terminal_groups"],
             independent_terms=sum(checked["independent_terminal"].get(key+"_groups",0)
                                   for key in ("positive","negative","tie")),
             sample_uniform=sample["uniform"],sample_extra=sample["corners"],
             id_sha256=ref["raw_ids"],compiled_unit=seal["compile"].get("unit_sha256"))
        item.update({x:flags.get(x,0) for x in MEASURES})
        require(item["proof_groups"]==item["independent_terms"] and
                item["proof_groups"]==item["win_groups"]+item["lose_groups"]+item["tie_groups"] and
                item["band"]==item["win_inputs"]+item["lose_inputs"]+item["tie_inputs"] and
                item["proved"]+item["failed"]==item["inputs"],"terminal accounting")
        items.append(item)
    require(len(items)==50 and len({r["compiled_unit"] for r in items})==1,"missing cases or changed source")
    return items,dict(wall_s=complete["seconds"],post_s=post["seconds"],oracle_compile_s=oracle["seconds"],
                      exact_front_items=front,integer_candidates=integer_work,physical_cpu=machine["name"],
                      cpu=machine["cpu"],primary_sha256=run.digest(OUT/"complete.json"),
                      replay_sha256=run.digest(audit.INTEGER/"complete.json"))


def spread(xs):
    return dict(min=min(xs),median=median(xs),max=max(xs))


def scope(rows):
    require(len(rows)==10 and sum(t["oracle_first"] for t in rows)==5,"counterbalancing")
    summary=dict(n=len(rows),v=rows[0]["v"],d=rows[0]["d"])
    for key in ("proof_s","oracle_s","ratio","first_s","proof_compile_s",
            "first_peak","through_timing_peak","whole_worker_peak","propose_s","replay_s",
            "load_prepare_s","clear_rebuild_s","write_sync_s","read_s","id_s"):
        summary[key]=spread([r[key] for r in rows])
    for key in (*MEASURES,"proof_wins","old_failures_in_domain","newly_strict","failed","proof_groups",
                "cold_certificate_bytes","zero_padding","sample_uniform","sample_extra","front_values"):
        summary[key]=sum(t[key] for t in rows)
    summary.update(strict_rate=summary["proved"]/summary["inputs"],
                   measured_fast_s=sum(r["proof_s"] for r in rows),
                   measured_direct_s=sum(r["oracle_s"] for r in rows),
                   speedups=spread([r["oracle_s"]/r["proof_s"] for r in rows]),
                   lower_by_at_least_20=sum(r["ratio"]<=.8 for r in rows))
    return summary


def report(save):
    rows,data=get_records()
    cohorts={(v,d):[r for r in rows if (r["v"],r["d"])==(v,d)] for v,d in model.SHAPES}
    data["conditions"]={f"{k[0]}-{k[1]}":scope(a) for k,a in cohorts.items()}
    width=[]
    for seed,_ in model.roster():
        a,b=[next(r for r in cohorts[64,d] if r["seed"]==seed) for d in (32,128)]
        require(a["id_sha256"]==b["id_sha256"] and a["failed"]==b["failed"]
                and a["ties"]==b["ties"] and a["refuted"]==b["refuted"],"width labels")
        width.append(dict(seed=seed,proof=b["proof_s"]/a["proof_s"],direct=b["oracle_s"]/a["oracle_s"],
                          peak=b["first_peak"]/a["first_peak"],active_delta=b["active_total"]-a["active_total"],
                          band_delta=b["band"]-a["band"],calls_delta=b["box_calls"]-a["box_calls"]))
    data["width_pairs"]=width
    data["d128_over_d32"]={name:spread([r[name] for r in width]) for name in ("proof","direct","peak")}
    data["report_sha256"]=run.digest(__file__)
    stream=StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    blob=stream.getvalue().encode("utf8")
    data["metrics_sha256"]=sha256(blob).hexdigest()
    if save:
        with (OUT/"metrics.csv").open("xb") as f:
            f.write(blob)
        run.write(OUT/"summary.json",data)
    require(json.loads((OUT/"summary.json").read_bytes())==data and
            (OUT/"metrics.csv").read_bytes()==blob,"results changed")
    for key,m in data["conditions"].items():
        print(key,m["proof_wins"],m["proof_s"]["median"],m["oracle_s"]["median"],m["ratio"]["median"],
              m["active_total"],m["band"],m["failed"],m["newly_strict"])
    print(data["d128_over_d32"])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    report(ap.parse_args().write)
