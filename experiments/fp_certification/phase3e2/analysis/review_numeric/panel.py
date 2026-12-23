"""Independent decode and aggregate of signed minima and local claims.

No spelling of a frontier unknown, F3/F4 gain or numerical owner enters
selection. The legacy candidate protocol controls which directions are listed.
"""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import product
from math import prod
import argparse
import json
from .common import Record,LOCK,wire,mem,sha,roster,cid,need,subcell,output

PARTS=("in","out","full","refine")
PRED=("both","neither","joint_only","unresolved")


def paired(r):
    before=r.old_raw("pre_f4/pre_f4.json.gz")
    after=r.old_raw("pre_f4/paired_f4.json.gz")
    report=r.seal["pre_f4"]
    pre,post=map(json.loads,(before,after))
    legacy=r.old("mechanism.json.gz")
    header=report["header"]
    need(header==pre["header"]==post["header"] and header["weight_sha256"]==r.identity
        and header["lock_sha256"]==LOCK and sha(before)==post["pre_f4_sha256"]==
        report["pre_f4_sha256"] and sha(after)==report["paired_f4_sha256"],"forecast chain")
    need(json.loads(r.raw("original/first.json"))==report,"pre-F4 first receipt")
    screen=pre["screen"]
    need(screen["weight"]==legacy["weight_sha256"]==r.identity and screen["mask"]==
        legacy["mask_sha256"] and screen["exp_pairs"]==legacy["exp_pairs"],"matched setup")
    events=[]
    scores={}
    forecast=[]
    candidates={x["index"]:x for x in screen["forecasts"]}
    global_pos=0
    need(len(candidates)==len(screen["forecasts"])==screen["candidate_count"],"repeated candidate")
    counts=Counter()
    for label in PARTS:
        lo=pre["parts"][label]
        hi=post["parts"][label]
        other=legacy["partitions"][label]
        need(lo["groups"]==hi["groups"]==other["groups"]==len(lo["minimum44"])==
           len(hi["minimum44"])==len(lo["predictions"]),"group mismatch")
        need(lo["inputs"]==hi["inputs"]==other["inputs"] and
             lo["group_sha256"]==hi["group_sha256"]==other["groups_sha256"],"old membership")
        for v,method in ((lo,"F3"),(hi,"F4")):
            stats=other["methods"][method]
            need(v["matrix_sha256"]==stats["matrix_sha256"] and stats["f0_failure_overlap"]==0,
                 "secondary matrix")
            word=int.from_bytes(bytes.fromhex(v["verdict_bits_little"]),"little")
            need(word.bit_count()==v["passing_groups"]==stats["groups"] and
                v["passing_inputs"]==stats["inputs"]==report["by_part"][label][method],
                "positive overlap")
            packed=bytearray((len(v["minimum44"])+7)//8)
            for i,t in enumerate(v["minimum44"]):
                if t>=16:
                    packed[i//8]|=1<<(i%8)
            need(packed.hex()==v["verdict_bits_little"],"inconsistent bitset")
        trend=Counter(groups=lo["groups"],inputs=lo["inputs"],F3_inputs=lo["passing_inputs"],
                      F4_inputs=hi["passing_inputs"],F3_groups=lo["passing_groups"],
                      F4_groups=hi["passing_groups"],gain=hi["passing_inputs"]-lo["passing_inputs"])
        hits=[]
        for ix,(l,h,which) in enumerate(zip(lo["minimum44"],hi["minimum44"],lo["predictions"],strict=True)):
            need(l<=h,"F4 value too low")
            active="both" if l>=16 else ("neither" if h<16 else "joint_only")
            pred=PRED[int(which)]
            forecast.append(pred)
            counts["predicted_"+pred]+=1
            counts["actual_"+active]+=1
            counts["total"]+=1
            counts["contradictions"]+=int(pred!="unresolved" and active!=pred)
            trend[active]+=1
            trend["strict44"]+=int(h>l)
            trend["strict40"]+=int((h>>4)>(l>>4))
            trend["beyond"]+=int((h>>4)-(l>>4)>200)
            if active=="joint_only":
                hits.append(ix)
            if global_pos in candidates:
                data=candidates[global_pos]
                need(data["forecast"]==pred and data["projected_F3"]==l and l<16,"candidate mismatch")
                trend["candidates"]+=1
                trend["candidate_exact"]+=int(data["point_value"])
                events.append(dict(seed=r.seed,label=label,index=ix,global_index=global_pos,group=data["options"],
                             F3=l,F4=h,interval80=data["ticks80"],size=data["population"],
                             M_count=data["branches"],edges=data["active_edges"]))
            global_pos+=1
        legacy_trend=other["F4_vs_F3"]
        need(legacy_trend["gained"]==trend["gain"] and legacy_trend["lost"]==0 and
             legacy_trend["tighter"]==trend["strict40"] and legacy_trend["beyond_grid_error"]==trend["beyond"],
             "gain comparison")
        need([c["index"] for c in hi["gains"]]==hits,"incomplete gain entries")
        scores[label]=trend
    need(sha(wire(forecast))==screen["pre_F4_digest"] and counts==Counter(report["counts"])==
         Counter(post["counts"]) and len(events)==len(candidates),"forecast replay")
    need(scores["in"]["inputs"]+scores["out"]["inputs"]==scores["full"]["inputs"]==64**4 and
         scores["out"]["inputs"]==scores["refine"]["inputs"],"panel size")
    return dict(summary=counts,by_part=scores,candidates=events)


def covers(ax,x):
    return all(t in r for t,r in zip(x,ax,strict=True))


def stage(scores,volume):
    if scores["P"]>0:
        return "prefix"
    if volume>1:
        if scores["S"]>0:
            return "signed"
        if scores["F"]>0:
            return "focus"
    return "none"


def controls(r,signal,failed):
    packet=r.old("controls.gz")
    verify=r.seal["trigger"]
    rows=signal["records"]
    triggers=packet["cells"]
    proofs=signal["proofs"]
    need([t["index"] for t in triggers]==[j for j,_ in proofs]==
         [i for i,t in enumerate(rows) if t[3]==0 and t[-1]>=-(1<<32)],"trigger identity")
    need(packet["events"]==verify["events"] and packet["scores"]==verify["scores"],"inconsistent seal")
    owners=defaultdict(dict)
    metrics=defaultdict(Counter)
    seen=Counter()
    cases=[]
    old_sites=defaultdict(list)
    obligation={rows[c["index"]][0] for c in triggers}
    for rec in rows:
        if rec[0] in obligation and rec[3]:
            old_sites[rec[0]].append(rec[2])
    comparisons=[]
    for cell,(index,posted) in zip(triggers,proofs,strict=True):
        root,level,axes,base,H,n,_,_=rows[index]
        need(cell["size"]==n==prod(map(len,axes)) and cell["level"]==level,"trigger cell")
        need(len(cell["directions"])==len(posted)==1,"this audit expects one unresolved direction")
        rec=cell["directions"][0]
        scores=rec["scores"]
        need(rec["rival"]==posted[0]["rival"] and scores["H"]==posted[0]["weighted"] and
             bool(H)==(scores["H"]>0),"H values")
        status={k:z>0 for k,z in scores.items()}
        status.update(H_or_N=status["H"] or status["N"],
                      H_or_N_relative=status["H"] or status["N_relative"],
                      mixed_or_relative=status["H_mixed"] or status["N_relative"],
                      H_or_N_no_focus=status["H"] or status["N_no_focus"])
        tag=stage(scores,n)
        need(status["N"]==(tag!="none"),"router")
        direct="multi" if n>1 else "single"
        changes="both" if status["H"] and status["N"] else "H_only" if status["H"] else (
                    "N_only" if status["N"] else "neither")
        examples=[(x,any(covers(a,x) for a in old_sites[root])) for x in product(*axes)]
        seen[direct+"_"+changes]+=1
        seen["calls"]+=1
        seen["visits"]+=n
        seen["direct_"+tag]+=1
        seen[direct+"_direct_"+tag]+=1
        for key in ("H_opt","S","F"):
            need(scores[key]>=scores[key+"_three"]>=scores[key+"_zero"],"multiplier order")
            seen[key+"_strict_exact"]+=int(rec["witnesses"][key]["strict"])
            seen[key+"_strict_tick"]+=int(scores[key]>scores[key+"_three"])
            seen[key+"_turns"]+=int(status[key] and not status[key+"_three"])
        for key,yes in status.items():
            counts=metrics[key]
            if not yes:
                continue
            counts["cells"]+=1
            counts["cells_multi" if n>1 else "cells_singleton"]+=1
            for x,covered in examples:
                need(cid(x) not in failed,"positive variant intersects F0 failure")
                if not covered:
                    owners[key].setdefault(x,(index,level,n,tag))
        cases.append(dict(seed=r.seed,index=index,depth=level,axes=axes,rival=rec["rival"],size=n,
            scores=scores,stage=tag,status=changes,
            inputs=[dict(x=x,F4=covered,failed=cid(x) in failed) for x,covered in examples]))
    for key,count in metrics.items():
        m=owners[key]
        count["net"]=len(m)
        count["net_first_multi"]=sum(v[2]>1 for v in m.values())
        for method in ("H","N"):
            count["more_than_"+method]=len(m.keys()-owners[method].keys())
            count["lost_vs_"+method]=len(owners[method].keys()-m.keys())
        need(count==Counter(packet["scores"][key]),"local ledger "+key)
    need(set(metrics)==set(packet["scores"]),"unvisited score")
    for x in sorted(set(owners["N"])|set(owners["H"])):
        a=owners["H"].get(x)
        b=owners["N"].get(x)
        kind="H_only" if not b else "N_only" if not a else (
             "H_earlier" if a[0]<b[0] else "N_earlier" if a[0]>b[0] else "simultaneous")
        seen["net_"+kind]+=1
        if b:
            seen["first_"+b[3]]+=1
        if not a or not b or a[0]!=b[0]:
            comparisons.append(dict(x=x,kind=kind,seed=r.seed,H=a,N=b))
        if a and b:
            seen["net_both"]+=1
    for k,n in seen.items():
        if k in packet["events"]:
            need(n==packet["events"][k],"owner conflict "+k)
    return dict(summary=seen,changes=comparisons,metrics=metrics),cases


def frontier(r,signal,failed):
    packet=r.old("frontier.gz")
    need(packet["header"]["weights"]==r.identity,"frontier weights")
    rows=signal["records"]
    n=packet["header"]["cells"]
    need(len(packet["claims"])==n and all(t[1]==0 for t in rows[:n]),"root order")
    tally=Counter()
    cases=[]
    for root,claim in enumerate(packet["claims"]):
        parent=rows[root][2]
        size=prod(map(len,parent))
        if type(claim) is int:
            tally["F4" if claim==0 else "reverse_F4"]+=size
            continue
        total=0
        occupied=set()
        for leaf in claim:
            code,kind=leaf[:2]
            ax=subcell(parent,code)
            vol=prod(map(len,ax))
            total+=vol
            for point in product(*ax):
                need(point not in occupied,"overlapping residual proof leaves")
                occupied.add(point)
            if type(kind) is int:
                tally["F4" if kind==0 else "reverse_F4"]+=vol
                continue
            typ="single" if vol==1 else "multi"
            tally[str(kind)]+=vol
            tally[str(kind)+"_"+typ]+=vol
            tally[str(kind)+"_groups_"+typ]+=1
            if kind=="?":
                need(vol==1,"non-singleton unknown")
            for x in product(*ax):
                if kind in ("N","H"):
                    need(cid(x) not in failed,"wrong frontier accept")
                if kind=="reverse":
                    need(cid(x) in failed,"wrong frontier rejection")
            if kind=="N":
                need(all(x["accepted"] for x in leaf[3]),"nonpositive N certificate")
            if kind in ("N","H","?"):
                cases.append(dict(seed=r.seed,root=root,axes=ax,size=vol,kind=kind,
                      rivals=[] if kind=="?" else [e["rival"] for e in leaf[2]],
                      failed=[cid(t) in failed for t in product(*ax)]))
        need(total==size,"frontier volume")
    v=r.seal["frontier"]["verified"]
    need(tally["F4"]+tally["H"]+tally["N"]==v["proved"] and
         tally["reverse_F4"]+tally["reverse"]==v["refuted"] and
         v["proved"]+v["refuted"]+tally["?"]==v["inputs"],"frontier totals")
    return dict(counts=tally,cases=cases)


def run(seed):
    r=Record(seed)
    r.weights()
    fore=paired(r)
    need(r.audit["digests"]["original/reference.gz"]==r.audit["digests"]["original/optimized.gz"],
         "changed implementation output")
    signal=r.old("optimized.gz")
    need(signal["header"]["weights"]==r.identity,"ledger weights")
    failed=r.failures()
    local,cases=controls(r,signal["ledger"],failed)
    extra=frontier(r,signal["ledger"],failed)
    mem()
    return dict(panel=seed,audit_sha256=r.status["audit"],model=r.archive,weights=r.identity,
                forecast=fore,controls=local,cases=cases,frontier=extra)


def combine(models):
    methods=defaultdict(Counter)
    parts=defaultdict(Counter)
    forecast=Counter()
    trigger=Counter()
    frontier=Counter()
    for r in models:
        forecast.update(r["forecast"]["summary"])
        trigger.update(r["controls"]["summary"])
        frontier.update(r["frontier"]["counts"])
        for label,count in r["controls"]["metrics"].items():
            methods[label].update(count)
        for label,vals in r["forecast"]["by_part"].items():
            parts[label].update(vals)
    return dict(forecast=forecast,trigger=trigger,methods=methods,parts=parts,frontier=frontier)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    batch=[]
    for i,seed in enumerate(roster()):
        batch.append(run(seed))
        if i%20==19:
            print(i+1,mem(),flush=True)
    summary=combine(batch)
    files=[Path(__file__),Path(__file__).with_name("common.py")]
    result=dict(scope="Sealed 4-64 cohort only, retrospective audit of archived projections, not a new experiment.",
                sources={p.name:sha(p.read_bytes()) for p in files},summary=summary,models=batch)
    output("panel.json",result,args.write)
    print(summary["forecast"],summary["trigger"],summary["frontier"],summary["parts"])


if __name__=="__main__":
    main()
