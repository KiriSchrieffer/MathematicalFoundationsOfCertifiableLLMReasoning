"""Read-only Phase 3E receipt audit.

No training, certification or F0 execution. Hash the compressed AND uncompressed
streams without parsing millions of rows. Reconcile independent summary fields.
A failed row stays in the target cohort at zero credit; its files are not moved.
"""
import argparse
from collections import Counter
from datetime import datetime
from fractions import Fraction
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from ..phase3d2 import lock
from ..phase3c.checker import GRAPH

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results"
GROSS = HERE.parents[1] / "gross_reproduction"
FROZEN = "07d2cd99273cd0c434e8d6454e32f9b867f437f2408e69cfe6442a5ce7cc9ccb"
TRAINING = "c19504a3f1c5ec8c950afdaad4097de6bcbd33de21b13a9f715950aaf1a5485f"
DOMAIN = 64**4
LIMIT = 4*1024**3
POLICIES = ("middle","signal")
ARMS = ("base","half","uniform","coupled","ranged","mixed")
CAPS = ("4096","16384","32768")
RECEIPTS = ("seal.json","sealed.json","warm.json","truth.json","assessment.json",
            "low.npy","fail.npy","root.json.gz","middle.json.gz","signal.json.gz")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def stamp(value):
    t = datetime.fromisoformat(value)
    need(t.utcoffset() is not None,"no timezone")
    return t


def read(path):
    def reject(s):
        raise ValueError(f"nonfinite literal {s}")
    def unique(pairs):
        value=dict(pairs)
        need(len(value)==len(pairs),"duplicate key")
        return value
    return json.loads(path.read_bytes(),parse_constant=reject,object_pairs_hook=unique)


def digest(path, *, raw=False):
    h=sha256()
    with (gzip.open if raw else open)(path,"rb") as stream:
        while block:=stream.read(1024*1024):
            h.update(block)
    return h.hexdigest()


def validate_weights(path, expected, matrices=None):
    need(digest(path)==expected,"model archive digest")
    grids={}
    with np.load(path,allow_pickle=False) as values:
        shapes={k:(32,32) for k in "QKVO"}
        shapes.update(E=(64,32),P=(4,32),U=(32,64))
        need(sorted(values.files)==sorted(shapes),"model names")
        for name,shape in shapes.items():
            a=values[name]
            need(a.dtype.str=="<f4" and a.shape==shape and np.isfinite(a).all(),"nonfinite or malformed weights")
            if matrices is not None:
                need(sha256(a.tobytes()).hexdigest()==matrices[name],"tensor digest")
            # All binary32 grid integers can be exactly represented in binary64.
            grids[name]=[[int(t) for t in row] for row in np.ldexp(a.astype(np.float64),149)]
    return sha256(json.dumps(grids,separators=(",",":"),sort_keys=True).encode("ascii")).hexdigest()


def prospect(folder,seed,entry,config,derived):
    need(digest(folder/"training.json")==entry["training_sha256"],"training receipt")
    info=read(folder/"training.json")
    claim=read(folder/"attempt.json")
    need(digest(folder/"attempt.json")==info["attempt_sha256"],"attempt digest")
    need(info["seed"]==claim["seed"]==entry["seed"]==seed and
         info["attempt"]==claim["attempt"]==entry["attempt"]==1 and
         info["process"]==claim["process"]==entry["process"] and
         info["status"]==entry["status"]=="success","training attempt")
    need(info["config"]==claim["config"]==config and
         info["derived"]==claim["derived"]==derived and
         all(info[k+"_seed"]==v for k,v in derived.items()),"training config")
    need(info["started"]==claim["started"] and stamp(info["started"])<stamp(info["ended"]),"training times")
    need(digest(folder/"train.csv")==info["log_sha256"] and
         digest(folder/"inputs.npz")==info["input_sha256"],"training input or log")
    steps=(folder/"train.csv").read_bytes().splitlines()
    need(len(steps)==3001 and steps[0]==b"step,pre_update_loss,pre_update_correct,total","training length")
    for i,line in enumerate(steps[1:],1):
        step,loss,hits,batch=line.split(b",")
        need(int(step)==i and math.isfinite(float(loss)) and int(batch)==128 and 0<=int(hits)<=128,"training log")
    with np.load(folder/"inputs.npz",allow_pickle=False) as samples:
        need(sorted(samples.files)==["test","train"],"sample keys")
        for name,n in (("train",384000),("test",1024)):
            a=samples[name]
            need(a.dtype==np.uint8 and a.shape==(n,4) and a.max()<64 and
                 sha256(a.astype("<i8").tobytes()).hexdigest()==info[name+"_tensor_sha256"] and
                 info[name]["total"]==n,"sample digest")
    need(info["sha256"]==entry["sha256"],"training model digest")
    return info


def ids(folder,name,n):
    values=np.load(folder/f"{name}.npy",allow_pickle=False)
    need(values.dtype==np.dtype("<u4") and values.shape==(n,) and
         (not n or (values[-1]<DOMAIN and np.all(values[1:]>values[:-1]))),"invalid "+name+" population")
    return values


def truth_check(folder,t,sigs):
    need(t["graph"]==GRAPH and t["total"]==DOMAIN and t["workers"]==1 and
         t["low_interval"]=="(0,1/100]" and t["fail_sha256"]==sigs["fail.npy"]
         and t["low_sha256"]==sigs["low.npy"],"F0 graph or digests")
    build=t["build"]
    require_sources={"source_sha256":"../phase3d/margins.cpp","driver_sha256":"../phase3c/exhaustive.py",
                     "f0_source_sha256":"../phase3c/exhaustive.cpp","margin_driver_sha256":"../phase3d/margins.py",
                     "truth_sha256":"truth.py"}
    need(build["snapshot_sha256"]==FROZEN and all(digest(HERE/path)==build[k] for k,path in require_sources.items())
         and {"-ffp-contract=off","-fno-fast-math"}<=set(build["flags"]),"F0 source or compiler")
    c=t["status_counts"]
    need(set(c)=={"strict","correct_tie","wrong_tie","wrong_unique"} and
         all(type(v) is int and v>=0 for v in c.values()) and sum(c.values())==DOMAIN
         and c["strict"]==t["strict"]==DOMAIN-t["failed"] and t["correct"]==c["strict"]+c["correct_tie"]
         and t["ties"]==c["wrong_tie"]+c["correct_tie"] and 0<=t["low"]<=c["strict"],"F0 census")
    fail,low=ids(folder,"fail",t["failed"]),ids(folder,"low",t["low"])
    need(not np.intersect1d(fail,low,assume_unique=True).size,"failure in low positives")
    audit=t["audit"]
    probes=audit["logit_probes"]+[audit["closest_to_zero"]]
    need(len(probes)==22 and audit["full_logits_compared"]==len(probes)*64,"F0 probes")
    for rec in probes:
        x=rec["x"]
        idx=int(np.ravel_multi_index(x,(64,)*4))
        val=Fraction(rec["gap"])
        need(max(x)==rec["target"]!=rec["rival"] and (val<=0)==(idx in fail)
             and (0<val<=Fraction(1,100))==(idx in low) and
             (rec["status"]==0)==(val>0),"F0 probe/ID mismatch")


def histogram(p,key,count,near,subset=False):
    sizes=p[key+"_by_size"]
    need(all(str(int(k))==k and 1<=int(k)<=DOMAIN and type(v) is int and v>0
             and (subset or v%int(k)==0) for k,v in sizes.items()),key+" first-size entries")
    s=sizes.get("1",0)
    need(sum(sizes.values())==count==p[key+"_multi"]+s and s==p[key+"_single"] and
         0<=p[key+"_single_low"]<=min(s,near) and near-p[key+"_single_low"]<=p[key+"_multi"],
         key+" first-size census")


def profile(p,a):
    prior,pl,N,P=a["prior"],a["prior_low"],a["low"],a["strict"]
    b,h=p["base_total"],p["half_total"]
    bl,hl=p["base_low"],p["half_low"]
    for key in ARMS:
        total,low=p[key+"_total"],p[key+"_low"]
        need(prior<=b<=total<=h<=P and pl<=bl<=low<=hl<=N and
             b-bl<=total-low<=h-hl<=P-N and prior-pl<=b-bl,"ablation not nested")
        delta=total-prior
        if key in ("base","half"):
            need(delta==p[key+"_added"] and P-total==p[key+"_missed"],key+" additions")
            histogram(p,key,delta,low-pl)
        else:
            single=p[key+"_gain_single"]
            need(0<=single<=p[key+"_single"]<=delta and total-b==p[key+"_gain"]==
                 single+p[key+"_gain_multi"] and p[key+"_gain_multi"]>=0,"ablation accounting")
    n=h-b
    l=hl-bl
    histogram(p,"gain",n,l,True)
    need(all(count<=p["half_by_size"].get(size,0) for size,count in p["gain_by_size"].items()),
         "gain histogram not a subset")
    need(p["gain"]==n and p["gain_low"]==l and p["gain_pp"]==100*n/DOMAIN and
         p["gain_low_pp"]==(100*l/N if N else None) and
         p["missed_reduction"]==(n/(P-b) if P>b else None) and
         p["missed_reduction_low"]==(l/(N-bl) if N>bl else None),"paired reduction")
    need(h-p["mixed_total"]==p["half_over_mixed"]==p["half_over_mixed_single"]+p["half_over_mixed_multi"]
         and hl-p["mixed_low"]==p["half_over_mixed_low"] and
         0<=p["half_over_mixed_single"]<=p["half_over_mixed"] and
         p["half_over_mixed_single"]<=p["gain_single"] and
         p["half_over_mixed_multi"]<=p["gain_multi"],"radius ablation")


def pair(p,left,right,low,prior):
    for name in ("half","base"):
        v=p if name=="half" else p["base"]
        plus,minus=v["gained"],v["lost"]
        u,w=v["gained_low"],v["lost_low"]
        need(v["net"]==plus-minus==left[name+"_total"]-right[name+"_total"] and
             v["net_low"]==u-w==left[name+"_low"]-right[name+"_low"] and
             v["net_pp"]==100*(plus-minus)/DOMAIN and
             v["net_low_pp"]==(100*(u-w)/low if low else None),"bidirectional diff")
        for key,side,n,l in (("gained",left,plus,u),("lost",right,minus,w)):
            histogram(v,key,n,l,True)
            need(0<=l<=n<=side[name+"_total"]-prior and
                 all(count<=side[name+"_by_size"].get(size,0) for size,count in v[key+"_by_size"].items()),
                 "pair subset")


def monotone(old,new):
    for k in ARMS:
        for suffix in ("_total","_low","_single"):
            need(old[k+suffix]<=new[k+suffix],"decreasing "+k+suffix)
        if k in ("base","half"):
            need(all(count<=new[k+"_by_size"].get(size,0) for size,count in old[k+"_by_size"].items()),
                 "lost first credit")


def levels(a,s):
    need(a["false_accepted"]==0 and a["prior"]==s["prior"]==DOMAIN-a["residual"] and
         0<=a["prior_low"]<=min(a["low"],a["prior"]) and a["roots"]==s["common"]["root_count"],
         "common coverage")
    exact=a["exact"]
    for policy in POLICIES:
        arm=a["policies"][policy]
        counts=s["policies"][policy]["levels"]
        need(len(arm["levels"])==len(counts)==5 and set(arm["budgets"])==set(CAPS),"required levels")
        previous=None
        pre_base=a["prior"]
        stops={}
        cum=0
        calls=exact["policies"][policy]
        details=calls["details"]
        indices=[d["index"] for d in details]
        need(indices==sorted(set(indices)) and len(details)==calls["calls"] and
             0<=calls["projection_only"]<=min(arm["levels"][-1]["gain"],calls["exact_positive"]*DOMAIN),
             "duplicate check or projection")
        for d,(p,c,timing) in enumerate(zip(arm["levels"],counts,s["policies"][policy]["timing"],strict=True)):
            profile(p,a)
            need(0<=p["groups"]<=p["inspected"] and 0<=p["half_calls"]<=p["groups"] and
                 p["half_calls"]<=timing["half_population"]<=p["inspected"],"invalid layer population")
            need([p["groups"],p["inspected"],p["base_total"],p["half_total"]]==c and
                 [timing[k] for k in ("depth","cells","population","half_calls","half_rivals")]==
                 [d,p["groups"],p["inspected"],p["half_calls"],p["half_rivals"]] and p["depth"]==d,"layer receipt")
            if previous is None:
                need(p["inspected"]==a["residual"],"root population")
            else:
                monotone(previous,p)
                need(p["groups"]%2==0 and p["groups"]<=2*previous["groups"] and
                     p["groups"]<=p["inspected"]<=previous["inspected"]-
                        (previous["base_total"]-pre_base),"siblings or child population")
            used=[x for x in details if x["depth"]==d]
            need(all(cum<=x["index"]<cum+p["groups"] for x in used) and len(used)==p["half_calls"]
                 and sum(x["cases"] for x in used)==timing["half_population"] and
                 sum(len(x["rivals"]) for x in used)==p["half_rivals"],"exact audit by depth")
            cum+=p["groups"]
            stops[cum-counts[0][0]]=p
            if previous is not None:
                pre_base=previous["base_total"]
            previous=p
        need(sum(x["cases"] for x in details)*63==calls["exact_rival_visits"] and
             sum(len(x["rivals"]) for x in details)==calls["rivals"],"exact audit counts")
        for sign,name in ((-1,"negative"),(0,"zero"),(1,"positive")):
            need(sum(x["old_sign"]==sign for x in details)==calls["exact_"+name],"exact signs")
        for x in details:
            flags=x["passes"]
            need(x["cases"]>0 and 0<=x["projection_gap44"]<=2112 and
                 len(x["mixed"])==len(set(x["rivals"]))==len(x["rivals"])>0 and
                 all(0<=j<64 for j in x["rivals"]) and flags["mixed"]==(min(x["mixed"])>0) and
                 (flags["weighted"] or not any(flags.values())) and
                 x["old_sign"] in (-1,0,1) and (x["old_floor80"]<0)==(x["old_sign"]<0),"exact audit entry")
        for cap,p in arm["budgets"].items():
            profile(p,a)
            cut=min(cum-counts[0][0],int(cap))
            need(p["windows"]==cut and cut%2==0 and p["initial_groups"]==counts[0][0],"budget")
            if cut in stops:
                need(all(stops[cut][key]==val for key,val in p.items() if key not in ("initial_groups","windows")),
                     "budget versus depth")
            stops[cut]=p
        ordered=[v for _,v in sorted(stops.items())]
        for p,q in zip(ordered,ordered[1:]):
            monotone(p,q)
    for field in ("calls","rivals","exact_positive","exact_zero","exact_negative","exact_rival_visits"):
        need(exact[field]==sum(exact["policies"][pol][field] for pol in POLICIES),"exact total")
    need(exact["dual_forward_inputs"]<=a["residual"] and exact["distinct_checks"]<=exact["calls"],
         "impossible deduplication totals")
    need(len(a["pairs"]["levels"])==5 and set(a["pairs"]["budgets"])==set(CAPS),
         "missing comparison levels")
    need(a["policies"]["signal"]["levels"][0]==a["policies"]["middle"]["levels"][0],
         "starting groups differ")
    for part in ("levels","budgets"):
        for index in (range(5) if part=="levels" else CAPS):
            pair(a["pairs"][part][index],a["policies"]["signal"][part][index],
                 a["policies"]["middle"][part][index],a["low"],a["prior"])


def identity(item,cohort,seed):
    need((item["cohort"],item["seed"])==(cohort,seed),"receipt identity")


def verify_case(folder,cohort,seed,archive,grid,worker):
    start,seal,checked,warm,truth,a,complete,res=[
        read(folder/name) for name in ("started.json","seal.json","sealed.json","warm.json",
                                       "truth.json","assessment.json","complete.json","resource.json")]
    for x in (start,seal,a,complete):
        identity(x,cohort,seed)
    need(start["version"]==seal["version"]==FROZEN and start["worker"]==worker,"worker version")
    dates=[stamp(x["utc"]) for x in (start,seal,checked,warm,a,complete,res)]
    need(dates==sorted(dates),"receipt chronology")
    need(0<checked["wall_s"]<=300 and 0<checked["process_s"] and res["elapsed_s"]>=checked["wall_s"]
         and res["exit"]==0 and 0<res["supervisor_peak_bytes"]<=LIMIT and
         0<seal["peak_bytes"]<=checked["peak_bytes"]<=complete["peak_bytes"]<=LIMIT,"resource guard")
    files=complete["files"]
    need(set(files)==set(RECEIPTS) and all(digest(folder/k)==h for k,h in files.items()),"complete file digest")
    need(checked["sha256"]==files["seal.json"],"sealed digest")
    first,replay=seal["production"],seal["replay"]
    for rec in (first,replay):
        c=rec["common"]
        need(rec["archive"]==archive and rec["weights"]==grid and rec["prior"]==c["certified"]
             and c["remaining"]+rec["prior"]==DOMAIN and c["root_count"]<=c["remaining"]
             and len(c["levels"])<=5 and 0<c["total_s"]<=rec["common_s"]<=rec["shared_s"]<=rec["wall_s"],
             "seal metadata")
        need(set(rec["policies"])==set(POLICIES) and all(
            rec["root"]["io_s"]>0 and 0<rec["policies"][p]["io_s"]<=rec["policies"][p]["own_s"]
            for p in POLICIES),"phase I/O")
        need(rec["shared_s"]+sum(rec["policies"][p]["own_s"] for p in POLICIES)<=rec["wall_s"],
             "unaccounted policy time")
    prior_meta=lambda rec:{k:v for k,v in rec["common"].items() if not k.endswith("_s")}
    need(prior_meta(first)==prior_meta(replay) and first["wall_s"]+replay["wall_s"]<=checked["wall_s"],
         "initial table replay")
    need(list(first["policies"])==list(POLICIES) and list(replay["policies"])==list(reversed(POLICIES)),
         "cold order")
    for item in ("root",*POLICIES):
        path=folder/f"{item}.json.gz"
        x,y=(r["root"] if item=="root" else r["policies"][item] for r in (first,replay))
        need(path.stat().st_size==x["bytes"]==y["bytes"] and x["sha256"]==y["sha256"]==digest(path,raw=True),
             "raw replay digest "+item)
        if item!="root":
            need(x["levels"]==y["levels"] and len(x["timing"])==len(y["timing"])==5,"cold comparison")
            for t,u in zip(x["timing"],y["timing"],strict=True):
                need(all(t[k]==u[k] for k in ("depth","cells","population","half_calls","half_rivals"))
                     and 0<=t["half_s"]<=t["elapsed"] and 0<=u["half_s"]<=u["elapsed"],"replay work")
    rng=np.random.Generator(np.random.PCG64([20261222,seed]))
    need(warm["seed"]==seed and warm["orders"]==[rng.permutation(POLICIES).tolist() for _ in range(6)]
         and set(warm["tests"])==set(POLICIES) and all(
         len(rows)==6 and all(0<=row["half_s"]<=row["wall_s"] and row["wall_s"]>0 for row in rows)
         for rows in warm["tests"].values()),"hot repetitions/order")
    need(a["domain"]==DOMAIN and all(a[k]==truth[k] for k in ("strict","low","failed"))
         and truth["weight_sha256"]==a["weight_sha256"]==grid,"assessment binding")
    truth_check(folder,truth,files)
    levels(a,first)
    dev=cohort=="official" and seed in (123,17194,1951)
    if dev:
        prior=read(lock.ROOT/"results"/f"fresh-{seed}.json")["evidence"]
        need(prior["weight_sha256"]==grid and prior["prior"]==first["prior"] and
             all(prior[k]==first["common"][k] for k in ("mask_sha256","initial_sha256")) and
             all(prior["policies"][p]["levels"]==first["policies"][p]["levels"] for p in POLICIES),
             "development levels changed")
        base=HERE.parent
        with np.load(base/f"phase3d/results/margins-{seed}.npz",allow_pickle=False) as tab:
            low_ids=tab["ids"][(tab["bins"]>0)&(tab["bins"]<=4)]
        need(np.array_equal(low_ids,np.load(folder/"low.npy",allow_pickle=False)) and
             np.array_equal(np.load(base/f"phase3c/results/failed-{seed}.npy",allow_pickle=False),
                            np.load(folder/"fail.npy",allow_pickle=False)), "development F0 ID sets changed")
    final=a["policies"]["signal"]["levels"][-1]
    return dict(status="verified",domain=DOMAIN,strict=truth["strict"],low=a["low"],failed=a["failed"],
                signed_gain=final["gain"],signal_base=final["base_total"],signal_half=final["half_total"],
                middle_half=a["policies"]["middle"]["levels"][-1]["half_total"],
                false_accepted=a["false_accepted"],certification_s=checked["wall_s"],
                peak_bytes=max(complete["peak_bytes"],res["supervisor_peak_bytes"]),development=dev,
                exact_checks=a["exact"]["calls"],projection_only=sum(a["exact"]["policies"][k]["projection_only"]
                for k in POLICIES),complete_sha256=digest(folder/"complete.json"),
                resource_sha256=digest(folder/"resource.json"),start_sha256=digest(folder/"started.json"))


def totals(models):
    ok=[x for x in models if x["status"]=="verified"]
    result={key:sum(x[key] for x in ok) for key in
            ("strict","low","failed","signed_gain","signal_base","signal_half","middle_half","false_accepted",
             "exact_checks","projection_only")}
    result.update(planned=len(models),checked=len(ok),domain=len(ok)*DOMAIN,full_domain=len(models)*DOMAIN,
                  conservative_signal_pct=100*result["signal_half"]/(len(models)*DOMAIN) if models else None,
                  max_certification_s=max((x["certification_s"] for x in ok),default=None),
                  max_peak_bytes=max((x["peak_bytes"] for x in ok),default=None))
    return result


def run(partial=False):
    issues=[]
    def global_need(condition,reason):
        if not condition:
            issues.append(reason)
    snapshot=read(lock.LOCK)
    global_need(digest(lock.LOCK)==FROZEN and snapshot["sources"]==lock.inventory()
                and snapshot["config"]==lock.config() and snapshot["development_evidence"]==lock.evidence(),
                "frozen package mismatch")
    roster=snapshot["config"]["cohorts"]
    planned=[(panel,s) for panel in ("official","prospective") for s in roster[panel]]
    batch=read(ROOT/"batch.json")
    global_need(batch["order"]==[list(x) for x in planned] and len(planned)==183,"batch order/size")
    global_need(stamp(snapshot["created_utc"])<stamp(batch["utc"]) and batch["limit"]>0 and
                snapshot["environment"]==batch["environment"] and batch["worker"]==digest(HERE/"worker.py")
                and batch["supervisor"]==digest(HERE/"schedule.py"),"batch configuration or sources")
    audit=read(ROOT/"audit-ready.json")
    global_need(audit=={n:digest(HERE/n) for n in ("assess.py","truth.py")},"audit source mismatch")
    tr=read(ROOT/"training_summary.json")
    cfg=tr["config"]
    global_need(digest(ROOT/"training_summary.json")==TRAINING,"training summary changed")
    global_need(cfg["freeze_sha256"]==FROZEN and cfg["driver_sha256"]==digest(HERE/"train.py")
                and cfg["training_source_sha256"]==digest(GROSS/"scripts"/"train.py")
                and cfg["seed_source_sha256"]==digest(GROSS/"scripts"/"extract.py") and
                cfg["threads"]==cfg["interop"]==1 and cfg["steps"]==3000 and cfg["batch"]==128
                and cfg["optimizer"]=="AdamW" and cfg["device"]=="cpu" and cfg["deterministic"],"training source or config")
    global_need([r["seed"] for r in tr["records"]]==roster["prospective"] and
                len({r["process"] for r in tr["records"]})==1 and tr["successes"]==32 and not tr["failures"],
                "prospective training log")
    training={r["seed"]:r for r in tr["records"]}
    official=read(GROSS/"models"/"4-64.json")["models"]
    models=[]
    grids={}
    previous_end=stamp(snapshot["created_utc"])
    seen=Counter()
    starts=[]
    for panel,seed in planned:
        item=dict(cohort=panel,seed=seed)
        models.append(item)
        folder=ROOT/panel/str(seed)
        try:
            if panel=="prospective":
                info=prospect(folder,seed,training[seed],cfg,roster["prospective_derived"][str(seed)])
                need(stamp(info["started"])>=previous_end,"training order or overlap")
                previous_end=stamp(info["ended"])
                for key in ("init_sha256","train_tensor_sha256","test_tensor_sha256"):
                    seen[key,info[key]]+=1
                archive=info["sha256"]
                grid=validate_weights(folder/"model.npz",archive,info["matrix_sha256"])
            else:
                archive=official[str(seed)]["sha256"]
                grid=validate_weights(GROSS/"models"/f"4-64-{seed}.npz",archive)
            need(grid not in grids,f"model identical to {grids.get(grid)}")
            grids[grid]=(panel,seed)
            item.update(model_sha256=archive,weight_sha256=grid)
            if (folder/"started.json").exists():
                start=read(folder/"started.json")
                starts.append((start["clock"],panel,seed))
                if panel=="prospective":
                    need(stamp(start["utc"])>=previous_end,"worker before training completed")
            if (folder/"quarantine.json").exists():
                rec=read(folder/"quarantine.json")
                item.update(status="quarantined",stage=rec["stage"],reason=rec.get("message",rec["kind"]),
                            quarantine_sha256=digest(folder/"quarantine.json"))
            elif not (folder/"resource.json").exists():
                item.update(status="pending")
            else:
                item.update(verify_case(folder,panel,seed,archive,grid,batch["worker"]))
        except Exception as e:
            item.update(status="integrity_error",reason=f"{type(e).__name__}: {e}")
    global_need(len(grids)==183 and len(seen)==96 and max(seen.values(),default=0)==1,"distinct weights or train inputs")
    global_need(previous_end<=stamp(tr["completed"]),"training dates")
    extras=[]
    for panel in ("official","prospective"):
        allowed={str(seed) for seed in roster[panel]}
        extras.extend(str(x.relative_to(ROOT)) for x in (ROOT/panel).iterdir()
                      if x.is_dir() and x.name not in allowed)
    global_need(not extras,f"unexpected model folders {extras}")
    # Concurrent workers can enter Python out of order. Only the scheduler's
    # declared order is binding; record arrival inversions without reordering.
    inversions=[[x[1:],y[1:]] for x,y in zip(starts,starts[1:]) if x[0]>y[0]]
    pending=[(r["cohort"],r["seed"]) for r in models if r["status"]=="pending"]
    isolated=[r for r in models if r["status"] not in ("verified","pending")]
    dev=roster["development"]
    panels={"official":[x for x in models if x["cohort"]=="official"],
            "official_excluding_development":[x for x in models if x["cohort"]=="official" and x["seed"] not in dev],
            "development":[x for x in models if x["cohort"]=="official" and x["seed"] in dev],
            "prospective":[x for x in models if x["cohort"]=="prospective"]}
    status="quarantined" if issues or isolated else ("partial" if partial else "incomplete") if pending else "passed"
    return dict(status=status,counts=dict(Counter(x["status"] for x in models)),models=models,pending=pending,
                isolated=isolated,global_issues=issues,cohorts={k:totals(v) for k,v in panels.items()},
                totals=totals(models),snapshot_sha256=FROZEN,training_summary_sha256=digest(ROOT/"training_summary.json"),
                batch_sha256=digest(ROOT/"batch.json"),audit_ready_sha256=digest(ROOT/"audit-ready.json"),
                integrity_sha256=digest(Path(__file__)),unique_weight_payloads=len(grids),
                observed_worker_start_inversions=inversions,training_attempts=len(training),
                scope="Receipt and census consistency. Byte hashes streamed, no numerical model or tree re-execution.")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--partial",action="store_true")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    report=run(args.partial)
    if args.output:
        with args.output.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write("\n")
    print(json.dumps({k:report[k] for k in ("status","counts","global_issues","cohorts","isolated",
                                           "observed_worker_start_inversions")},indent=2))
    raise SystemExit(0 if report["status"] in ("passed","partial") else 1)
