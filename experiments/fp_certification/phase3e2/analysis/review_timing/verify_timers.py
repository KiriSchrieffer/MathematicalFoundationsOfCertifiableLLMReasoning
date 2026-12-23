"""Independent ledger checks. No compiler, scan, native solver, or trainer is invoked."""
from statistics import median
from evidence import *

LEGACY=("reference","optimized","frontier")
TIMER=("proof","scan")
ARMS=("pair","column","gate")
FIXED=("trial/config.py","trial/timing.py","trial/metrics.py","trial/oldmath.py",
        "trial/worker.py","trial/checks.py","trial/training.py","trial/freeze.py",
        "pipeline.py","scripts/paired.py","fast/engine.py","fast/packet.py","fast/box.py",
        "fast/ids.cpp","fast/standalone.py","exhaustive/engine.py","exhaustive/strict.cpp",
        "configs/SPEED.md","configs/PROSPECTIVE.md")
GROUPS=("inputs","band","reverse","proved","refuted","ties")


def guarded_sources(doc):
    names=set(FIXED)
    for path in doc["sources"]:
        if path.startswith(("fast/","verification/sparse","verification/gate","verification/scale")):
            if Path(path).name.startswith("test"):continue
            names.add(path)
    for f in names:read(BASE/f,doc["sources"][f])
    return sorted(names)


def stages(record,expected):
    for target,children in expected:
        require_sum=sum(record[k] for k in children)
        check(close(record[target],require_sum),"stage mismatch for "+target)
    check(all(math.isfinite(z) and z>=0 for z in record.values()),"invalid clock")


def pair_clocks(record,build):
    r=record["proof"]
    s=record["scan"]
    pt=r["seconds"]
    st=s["timing"]
    proof=record["proof_timing"]["wall"]
    scan=record["scan_timing"]["wall"]
    cp,cs=build["proof"]["compile"],build["scan"]["seconds"]
    stages(pt,[("candidate",("load_prepare","search_generate","archive")),
               ("checking",("clear_rebuild","reload","replay")),
               ("without_ids",("candidate","checking")),("total",("without_ids","materialize"))])
    stages(st,[])
    check(0<pt["total"]<=proof and cp==pt["build_separate"] and
          0<pt["materialize"]<pt["total"],"proof stage omitted")
    check(close(s["elapsed_s"],st["prepare"]+st["scan"]+st["compact"]) and
          sum(st[w] for w in ("validate_pack","front","exponent"))<=st["prepare"]+1.e-9
          and 0<s["elapsed_s"]<=scan and st["compact"]>0,"scan stage omitted")
    check(len(r["model"])==2 and all(v["mode"]=="shared_columns" for v in r["model"]),"two model preparations")
    for info,part in zip(r["model"],("load_prepare","clear_rebuild"),strict=True):
        check(0<=sum(info[k] for k in ("constants","front","projection"))<=pt[part]+1.e-8,
              "projection not charged")
    for role,field in (("produced","search_generate"),("verified","replay")):
        items=r[role]["seconds"]
        check(0<=items["total"]<=pt[field] and all(z>=0 for z in items.values()) and
              sum(z for k,z in items.items() if k!="total")<=items["total"]+1.e-8,
              "inner timestamp scope")
    check(all(0<record[a+"_timing"]["cpu"] and math.isfinite(record[a+"_timing"]["cpu"])
              for a in TIMER),"nonpositive process time")
    return dict(proof=proof,scan=scan,ratio=proof/scan,cold_ratio=(cp+proof)/(cs+scan),
                build_proof=cp,build_scan=cs,proof_cpu=record["proof_timing"]["cpu"],
                scan_cpu=record["scan_timing"]["cpu"],
                **{"proof_"+k:v for k,v in pt.items()},**{"scan_"+k:v for k,v in st.items()})


def build_check(plan,attempt,closed):
    stamp=closed["stamp"]
    check(stamp==attempt["stamp"] and "/" not in stamp and "\\" not in stamp,"compiler stamp")
    tree=DATA/"timing"/("binary_"+stamp)
    meta=load(tree/"build.json",attempt["programs"])
    a,b=meta["proof"],meta["scan"]
    for k in ("-O3","-mavx2","-mpopcnt","-mno-fma","-fno-fast-math","-ffp-contract=off","-mfpmath=sse"):
        check(k in a["flags"] and k in b["flags"],"asymmetric arithmetic flags")
    check(not a["parallel_compile"] and "-DTOP_GATE" in a["flags"] and "-DTRANSPOSE_V2" in a["flags"]
          and a["compiler"]==b["compiler"] and a["unit_sha256"]==plan["unit"] and
          b["source"]==b["source_sha256"]==plan["sources"]["exhaustive/strict.cpp"] and
          b["driver"]==plan["sources"]["exhaustive/engine.py"],"compiled version mismatch")
    for name,sig in a["sources"].items():
        check(sig==plan["sources"][name],"compiler source mismatch")
    check(min(a["compile"],b["seconds"])>0 and timestamp(meta["utc"])<=timestamp(attempt["utc"]),
          "build order")
    return meta


def legacy(proof,evidence,audit,tag,row):
    source=proof/"original"
    info=load(source/"seal.json",evidence["old"]["seal"])
    check(info["order"]==by_seed(4,tag["seed"],72,LEGACY),"old order")
    blobs=[]
    details={"original_order":"-".join(info["order"])}
    for name in LEGACY:
        meta=info[name]
        path=name+".gz"
        check(info["files"][path]==audit["digests"]["original/"+path],"legacy file digest")
        packet=read(source/path,info["files"][path])
        raw=gzip.decompress(packet)
        check(len(raw)==meta["uncompressed"] and len(packet)==meta["bytes"]==int(row[name+"_bytes"])
              and sha(raw)==meta["raw_sha256"] and meta["name"]==name,"old proof bytes")
        check(meta["header"]["weights"]==audit["weights"] and meta["source"]==audit["archive"],
              "old proof binding")
        if name!="frontier":
            check(meta["producer"]==meta["verified"] and
                  meta["verified"]["claimed"]==audit["methods"]["signal_H"],"old measured population")
            blobs.append((packet,raw))
        times=meta["times"]
        stages(times,[("candidate",("load","setup","search","save")),
                      ("checking",("reset_reload","rebuild","verify")),("total",("candidate","checking"))])
        for col,val in times.items():
            check(close(val,float(row[name+"_time_"+col])),"legacy timer table")
        check(0<times["compile_included"]<times["setup"]+times["rebuild"],"compilation fee")
        for group,stage in (("generation","setup"),("reconstruction","rebuild")):
            check(meta[group]["stage_time"]<=times[stage]+1.e-8,"stage timing")
        if name=="reference":
            check(close(meta["generation"]["compile_s"]+meta["reconstruction"]["compile_s"],
                        times["compile_included"]),"legacy double-compile total")
        if name!="frontier":
            details.update({name+"_"+k:v for k,v in times.items()})
    check(blobs[0]==blobs[1],"optimized does not deliver byte-identical evidence")
    check(info["reference"]["header"]==info["optimized"]["header"] and
          info["reference"]["verified"]==info["optimized"]["verified"],"different replay")
    details.update(legacy_bytes=len(blobs[0][0]),legacy_raw=len(blobs[0][1]),legacy_digest=sha(blobs[0][1]))
    a,b=details["reference_total"],details["optimized_total"]
    details.update(identical_ratio=b/a,
                   excluded_compile=(b-details["optimized_compile_included"])/(a-details["reference_compile_included"]))
    check(close(details["identical_ratio"],float(row["identical_ratio"])),"same proof ratio")
    return details


def same_stats(counts,terminal,producer,checked):
    for group in GROUPS:
        check(counts[group]==producer[group]==checked[group],"three-way count "+group)
    check(counts["terminal_groups"]==checked["terminal_groups"] and
          counts["reverse_groups"]==producer["reverse_groups"] and
          Counter(checked["terminal"])==terminal and all(producer.get(k,0)==z for k,z in terminal.items()),
          "terminal or reverse count")


def audit_model(record,measured,trained,plan,csvrow,rankrow):
    entry=record["entry"]
    shape,seed=entry["shape"],entry["seed"]
    k=int(shape[0])
    path=Path(shape)/str(seed)
    timing=DATA/"timing"/path
    proof=DATA/"proof"/path
    prior=DATA/"training"/path
    tr=load(prior/"training.json",trained["record"])
    a=load(proof/"audit.json",measured["audit"])
    ev=load(proof/"evidence.json",a["seal"])
    closed=load(timing/"closed.json",record["record"])
    attempt=load(timing/"attempt.json",closed["attempt"])
    check(tr["entry"]==a["entry"]==ev["entry"]==closed["entry"]==attempt["entry"]==
          measured["entry"]==trained["entry"]==entry,"entry linkage")
    check(tr["status"]==trained["status"]=="success" and tr["attempt"]==1 and measured["status"]=="passed"
          and measured["exit"]==0 and not ev["dry"] and not a["dry"],"first attempt or measurement")
    check(tr["sha256"]==trained["digest"]==a["archive"]==ev["archive"] and
          trained["record"]==ev["training"] and measured["audit"]==rankrow["job"],"weight source digest")
    w=training_model(prior/"model.npz",tr)
    check(w==ev["weights"]==a["weights"]==csvrow["weights"]==rankrow["weights"],"model identity")
    check(timestamp(tr["ended"])<=timestamp(ev["started"])<=timestamp(ev["sealed"])
          <=timestamp(a["completed"])<=timestamp(attempt["utc"])<=timestamp(closed["utc"]),"timestamp order")
    check(ev["sparse"]["order"]==by_seed(k,seed,79,ARMS),"sparse order")
    compilation=build_check(plan,attempt,closed)
    settings=plan["settings"]
    reps=settings["repeats"][shape]
    check(closed["n"]==len(closed["results"])==len(attempt["orders"])==reps==(3 if k==4 else 1),
          "wrong repeat count")
    check(closed["batch_peak"]<settings["memory_bytes"],"peak memory")
    check({f.name for f in timing.iterdir()}=={"attempt.json","closed.json",
          *[f"result{n}.json" for n in range(reps)],*[f"repeat{n}.gz" for n in range(reps)]},
          "unknown timing artifact")
    ids,ties=member_ids(proof,k,a)
    sparse=ev["sparse"]
    check(sha(ids)==closed["ids"]==sparse["ids"]==rankrow["failure_ids"],"ID digest")
    early=read(proof/"sparse"/"gate.gz",sparse["files"]["gate.gz"])
    check(early==read(proof/"sparse"/"column.gz",sparse["files"]["column.gz"]),"screen changed bytes")
    expected=dict(archive=a["archive"],weights=w,rule=RULE,graph=GRAPH,k=k,v=64,d=32,domain=64**k)
    body=gzip.decompress(early)
    check(sha(body)==sparse["identity"],"prior identity")
    counts,terms,member_key=unpack(body,expected,ids,ties)
    check(member_key==closed["ids"] and
          all(counts[k]==sparse["verified"][k] for k in GROUPS),"re-materialized complement")
    gate=load(proof/"sparse"/"gate.json",sparse["files"]["gate.json"])
    check(gate["identity"]==sparse["identity"] and gate["verified"]==sparse["verified"] and
          gate["bytes"]==len(early) and gate["uncompressed"]==len(body),"pre-timing manifest")
    base_order=by_seed(k,seed,93,TIMER)
    elapsed=[]
    for i,sig in enumerate(closed["results"]):
        results=load(timing/f"result{i}.json",sig)
        required_order=base_order if not i%2 else list(reversed(base_order))
        check(results["order"]==attempt["orders"][i]==required_order,"wrong blocked order")
        cert=results["proof"]
        scan=results["scan"]
        blob=read(timing/f"repeat{i}.gz")
        check(blob==early and cert["header"]==expected and cert["identity"]==sha(body)
              and cert["bytes"]==len(blob) and cert["uncompressed"]==len(body),
              "timed certificate bytes changed")
        check(results["ids"]==member_key and scan["source"]==expected["archive"] and
              scan["strict_only"] and scan["variant"]==3 and scan["graph"]==SCAN,
              "timed scan settings")
        check((scan["domain"],scan["strict"],scan["strict_wrong"],scan["target_ties"])==
              (counts["inputs"],counts["proved"],counts["refuted"],counts["ties"]),"scanner classifications")
        same_stats(counts,terms,cert["produced"],cert["verified"])
        row=pair_clocks(results,compilation)
        check(max(row["proof"],row["scan"])<settings["model_s"],"pair cap")
        elapsed.append(dict(shape=shape,seed=seed,repetition=i,first=required_order[0],
                            record=sig,ids=member_key,packet=sha(blob),bytes=len(blob),**row))
    seen=sum(v["proof"]+v["scan"] for v in elapsed)
    wall=(timestamp(closed["utc"])-timestamp(attempt["utc"])).total_seconds()
    check(seen<=wall+.002,"sum of pair wall clocks exceeds record")
    scalar={k:median(x[k] for x in elapsed) for k in elapsed[0] if "timed_"+k in csvrow}
    check({k[6:] for k in csvrow if k.startswith("timed_")}==set(scalar),"all timed metrics")
    for label,val in scalar.items():
        check(close(val,float(csvrow["timed_"+label])),"different reported value "+label)
    check(scalar["ratio"]==closed["median_ratio"],"median over pair ratios")
    info=dict(shape=shape,seed=seed,weights=w,attempt=closed["attempt"],receipt=record["record"],
              build=attempt["programs"],first=base_order[0],reps=reps,ids=member_key,proof_bytes=len(early),
              raw_bytes=len(body),before_sparse=gate["elapsed_total"],batch_peak=closed["batch_peak"],
              id_bytes=4*len(ids),total_pair_wall=seen,window=wall,untimed_window=wall-seen,**dict(counts),**scalar)
    if k==4:
        info.update(legacy(proof,ev,a,entry,csvrow))
    else:
        gain=int(rankrow["adaptive_full"])-int(rankrow["natural_full"])
        check(gain==int(csvrow["choice_gain"]) and close(float(csvrow["choice_pp"]),100*gain/64**5),
              "rank audit endpoint")
        info.update(rank_gain=gain,choice_pp=100*gain/64**5)
    return info,elapsed,attempt["utc"],closed["utc"]


def collect():
    pin()
    frozen=load(BASE/"configs"/"PROSPECTIVE.lock.json",LOCK)
    plan=frozen["protocol"]
    paths=guarded_sources(plan)
    check(plan["settings"]==dict(model_s=1800,memory_bytes=4*2**30,process_cap=8,min_free=3*2**30,
          repeats={"4-64":3,"5-64":1},paired_logical_core=2,train_workers=4,bootstrap_seed=202612222,
          replicates=10000,uniform=256,directed=32,targets=[.8,1.,.1],unit_of_analysis="model",
          familywise=.05,version="3E.2-independent-v1"),"locked settings")
    agenda=plan["enrollment"]["ordered"]
    timeline=load(DATA/"timing"/"complete.json",TIMED)
    jobs=load(DATA/"measurement.json",MEASURE)
    train=load(DATA/"training_summary.json")["records"]
    stats=load(DATA/"report"/"summary.json",SUMMARY)
    rankseal=load(RANK/"summary.json",RANKED)
    rankrows=table(RANK/"models.csv",rankseal["rows"])
    check(jobs["models"]==jobs["passed"]==len(train)==len(agenda)==len(rankrows)==208 and
          stats["eligible"]==stats["measured"]==208 and not stats["missing"] and stats["include_timing"],
          "all 208 models required")
    check(not plan["enrollment"]["skipped"] and
          [(a["shape"],a["seed"],a["index"]) for a in agenda]==
          [(shape,first+j,j) for shape,(first,n) in SUITES.items() for j in range(n)],"planned model order")
    check(len({x for row in agenda for x in row["derived"].values()})==832,"seed stream duplication")
    check(len(timeline)==128 and
          [v["entry"] for v in timeline]==[r for r in agenda if r["shape"] in ("4-64","5-64")],"short cohort order")
    for row,job,tr,rank in zip(agenda,jobs["records"],train,rankrows,strict=True):
        check(job["entry"]==tr["entry"]==row and job["audit"]==rank["job"] and
            tr["status"]=="success" and job["status"]=="passed" and job["exit"]==0,
            "enrollment accounting")
        record=load(DATA/"training"/row["shape"]/str(row["seed"])/"training.json",tr["record"])
        check(timestamp(frozen["utc"])<timestamp(record["started"]) and record["attempt"]==1,"prior lock")
    latest=max(timestamp(x["utc"]) for x in jobs["records"])
    tables=[]
    for s,n in (("4-64",96),("5-64",32)):
        rows=table(DATA/"report"/(s+".csv"))
        before=table(DATA/"before_timing"/(s+".csv"))
        check(len(rows)==len(before)==n and all(all(post[k]==value for k,value in pre.items())
              for pre,post in zip(before,rows,strict=True)),"pre-timing reference drift")
        tables+=rows
    models=[]
    pairs=[]
    previous=latest
    first=last=None
    build_stamp=set()
    for j,r in enumerate(timeline):
        pin()
        check(int(tables[j]["seed"])==r["entry"]["seed"] and tables[j]["shape"]==r["entry"]["shape"],
              "paired row order")
        record,trials,a,b=audit_model(r,jobs["records"][j],train[j],plan,tables[j],rankrows[j])
        check(previous<=timestamp(a)<=timestamp(b),"model clocks out of order")
        previous=timestamp(b)
        if first is None:first=a
        last=b
        models.append(record)
        pairs+=trials
        build_stamp.add(record["build"])
        if (j+1)%16==0:print(j+1,"verified",flush=True)
    check(len(build_stamp)==1 and len(pairs)==320,"build continuity")
    rates=Counter(d["shape"] for d in models)
    check(rates==Counter({"4-64":96,"5-64":32}),"missing models")
    check(len({x["weights"] for x in models})==128,"repeated weights")
    check(guarded_sources(plan)==paths,"source changed during audit")
    model_bytes=csv_rows(models)
    pair_bytes=csv_rows(pairs)
    doc=dict(scope="main paired timing only",lock=LOCK,measurement=MEASURE,timing=TIMED,
             rank_summary=RANKED,primary_report=SUMMARY,programs=sorted(build_stamp),
             checked_sources=paths,models=len(models),pairs=len(pairs),id_rows=sum(m["refuted"]+m["ties"] for m in models),
             verified_ties=sum(m["ties"] for m in models),first=first,last=last,
             final_proof_receipt=latest.isoformat(),model_rows=sha(model_bytes),pair_rows=sha(pair_bytes),
             files={s:sha(read(DATA/"report"/(s+".csv"))) for s in ("4-64","5-64")})
    save(HERE/"models.csv",model_bytes)
    save(HERE/"pairs.csv",pair_bytes)
    save(HERE/"bindings.json",wire(doc))
    return doc


if __name__=="__main__":
    summary=collect()
    print(summary["models"],summary["pairs"],summary["id_rows"],summary["verified_ties"])
