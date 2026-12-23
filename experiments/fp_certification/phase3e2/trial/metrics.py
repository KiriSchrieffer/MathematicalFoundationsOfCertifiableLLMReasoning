"""Frozen primary estimators and finite-model tables. Excludes unpublished or failed entries."""
from statistics import median
from math import comb,ceil
from fractions import Fraction
from collections import Counter
from pathlib import Path
import numpy as np
from .config import (read,gzread,put,gzput,wire,digest,OUT,TRAIN,BOOT,RESAMPLES,folder,parts,
                     require,signature,write,SIZES,background)
from ..scripts.rollup import csv_bytes
from ..heterogeneity import model
from ..numerics import isolation_audit


def summarize(raw,resamples=RESAMPLES,seed=BOOT):
    v=np.asarray(raw,dtype=np.float64)
    require(v.ndim==1 and len(v)>0 and np.isfinite(v).all(),"nonfinite estimate")
    sampled=np.random.Generator(np.random.PCG64(seed)).integers(len(v),size=(resamples,len(v)))
    x=v[sampled]
    return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),
                least=float(v.min()),most=float(v.max()),
                mean_interval=np.quantile(x.mean(axis=1),[.025,.975]).tolist(),
                median_interval=np.quantile(np.median(x,axis=1),[.025,.975]).tolist())


def primary(values,expected,cut,direction,location):
    require(direction in ("below","above") and location in ("median","mean") and
            0<len(values)<=expected,"primary endpoint")
    stat=summarize(values)
    wins=sum(int((r<cut) if direction=="below" else (r>cut)) for r in values)
    p=sum(comb(expected,j) for j in range(wins,expected+1))/(2**expected)
    rng=stat[location+"_interval"]
    criterion=(rng[1]<cut if direction=="below" else rng[0]>cut)
    return dict(**stat,eligible=expected,cutoff=cut,favorable=direction,primary=location,
                wins=wins,sign_p=p,all_records=len(values)==expected,
                interval_satisfies=bool(criterion))


def adjust(endpoints):
    order=sorted(endpoints,key=lambda tag:endpoints[tag]["sign_p"])
    price=0.
    for i,k in enumerate(order):
        obj=endpoints[k]
        price=max(price,min(1.,obj["sign_p"]*(len(order)-i)))
        obj.update(holm=price,meets_rule=bool(price<=.05 and obj["interval_satisfies"] and obj["all_records"]))
    return endpoints


def timing(row,expected,where):
    path=folder(where,row)
    closed=read(path/"closed.json")
    require(closed["entry"]==row and closed["ids"]==expected["ids"] and
            closed["attempt"]==digest(path/"attempt.json"),"wrong timed identity")
    attempt=read(path/"attempt.json")
    init=where/("binary_"+closed["stamp"])/"build.json"
    require(digest(init)==attempt["programs"],"changed binary receipt")
    build=read(init)
    load_proof=build["proof"]["compile"]
    load_scan=build["scan"]["seconds"]
    data=[]
    for i,signature0 in enumerate(closed["results"]):
        f=path/f"result{i}.json"
        require(digest(f)==signature0,"timing record changed")
        r=read(f)
        require(r["ids"]==expected["ids"] and r["order"]==attempt["orders"][i] and
                r["proof"]["identity"]==expected["identity"] and
                r["proof"]["verified"]["proved"]==r["scan"]["strict"],"timed result drift")
        g,h=r["proof_timing"]["wall"],r["scan_timing"]["wall"]
        data.append(dict(proof=g,scan=h,ratio=g/h,cold_ratio=(g+load_proof)/(h+load_scan),
           proof_cpu=r["proof_timing"]["cpu"],scan_cpu=r["scan_timing"]["cpu"],
           build_proof=load_proof,build_scan=load_scan,
           **{"proof_"+key:sec for key,sec in r["proof"]["seconds"].items()},
           **{"scan_"+key:sec for key,sec in r["scan"]["timing"].items()}))
    output={k:median(t[k] for t in data) for k in data[0]}
    require(len(data)==closed["n"] and output["ratio"]==closed["median_ratio"],"replicates")
    return output


def detail(row,base,info,with_time=False,timing_root=None):
    """Use only the co-sealed data for one independent unit."""
    k,v,d=parts(row["shape"])
    evidence=read(base/"evidence.json")
    require(info["seal"]==digest(base/"evidence.json") and
            info["weights"]==evidence["weights"] and evidence["entry"]==row,"evidence binding")
    result=dict(shape=row["shape"],seed=row["seed"],domain=v**k,weights=info["weights"],
                job_s=info["seconds"],process_mib=info["peak_bytes"]/2**20)
    scale=read(base/"rank/seal.json")
    order=read(base/"orders/seal.json")
    require(scale["header"]["weights"]==order["header"]["weights"]==info["weights"],"wrong solver model")
    count=order["results"]
    require(count==evidence["rank"]["actual"] and count["inputs"]==result["domain"] and
            count["natural_full"]==scale["natural"]["counts"]["joint"],"rank consistency")
    for key in ("exposed","exposed_tight","roots","rank_cells","all_budgets_tight","exact_0","exact_1",
                "exact_2","exact_full"):
        result[key]=count.get(key,0)
    for name in ("natural","chain","peel","adaptive","upper"):
        for b in ("0","1","2","full"):result[name+"_"+b]=count[name+"_"+b]
    for p in ("natural","mechanism"):
        data=scale[p]
        for label in ("joint","separate","coarse_joint","coarse_separate","joint_gain","full_cost"):
            result[p+"_"+label]=data["counts"][label]
        result[p+"_flip_groups"]=data["lower_bound_profile"]["ranks_flips"]
        result[p+"_tightened"]=data["lower_bound_profile"]["ranks_tighter"]
    for side,r in (("scale",scale),("order",order)):
        for name,x in r["times"].items():result[side+"_"+name+"_s"]=x
    result["scale_bytes"]=scale["bytes"]["compressed"]
    result["order_bytes"]=order["bytes_archive"]
    result["choice_gain"]=count["adaptive_full"]-count["natural_full"]
    result["choice_pp"]=100*result["choice_gain"]/result["domain"]
    result["choice_gap"]=count["upper_full"]-count["adaptive_full"]
    result["choice_upper_pp"]=100*result["choice_gap"]/result["domain"]
    result["uniform_strict"]=info["ranks"]["random"].get("strict",0)
    result["uniform_n"]=info["ranks"]["random"]["uniform"]
    if k in (4,5):
        actual=info["truth"]
        for key in ("strict","failed","wrong","target_ties","all_top_ties"):result[key]=actual[key]
        result["truth_s"]=actual["elapsed_s"]
        result["verified_strict"]=evidence["sparse"]["verified"]["proved"]
        require(result["verified_strict"]==actual["strict"]==info["ranks"]["full"]["strict"] and
                result["verified_strict"]+actual["target_ties"]+actual["wrong"]==result["domain"],"truth")
        credit=info["ranks"]["full"]
        for label in ("natural","chain","peel","adaptive","mechanism"):
            result["mixed_"+label]=credit["mixed"][label]
            result["pure_"+label]=credit["pure"][label]
        for path in ("pair","column","gate"):
            rec=read(base/"sparse"/(path+".json"))
            require(rec["verified"]["proved"]==actual["strict"] and rec["negative_digest"]==
                    evidence["sparse"]["ids"],"sparse comparison")
            for key in ("band","reverse","terminal_groups"):result[path+"_"+key]=rec["verified"][key]
            for key in ("win","lose","tie"):
                for endpoint in ("inputs","groups","singletons"):
                    code=key+"_"+endpoint
                    result[path+"_"+code]=rec["verified"]["terminal"].get(code,0)
            for key in ("slices","whole_pass","whole_reverse","all_rival_inputs","all_rival_classes"):
                result[path+"_"+key]=rec["produced"][key]
            result[path+"_s"]=rec["seconds"]["total"]
            result[path+"_bytes"]=rec["bytes"]
            result[path+"_integer_s"]=rec["integer_s"]
        if with_time:
            t=timing(row,evidence["sparse"],timing_root)
            result.update({"timed_"+k0:v0 for k0,v0 in t.items()})
    if k!=4:return result
    extra=info["methods"]
    for key in ("prior","signal_H","signal_F4","middle_H","middle_F4","frontier","ceiling",
                "false_accept","false_reject","missed","controls_visited"):
        result[key]=extra[key]
    result["low"]=actual["low"]
    result["split"]=result["signal_H"]-result["middle_H"]
    result["H"]=result["signal_H"]-result["signal_F4"]
    result["frontier_gain"]=result["frontier"]-result["signal_H"]
    result["shortfall"]=result["strict"]-result["signal_H"]
    result["unresolved"]=result["ceiling"]-result["frontier"]
    pre=extra["pre_f4"]
    for key in ("in","out","full","refine"):
        for name in ("F3","F4","input_gain","group_gain"):
            result[f"legacy_{key}_{name}"]=pre["by_part"][key][name]
    for name in ("predicted_unresolved","contradictions","total","actual_joint_only"):
        result["forecast_"+name]=pre["counts"].get(name,0)
    result["filtered"]=pre["candidates"]
    prior=read(base/"original/seal.json")
    a=prior["reference"]
    b=prior["optimized"]
    require(a["raw_sha256"]==b["raw_sha256"],"same coverage")
    for name in ("reference","optimized","frontier"):
        result[name+"_bytes"]=prior[name]["bytes"]
        for key,x in prior[name]["times"].items():result[name+"_time_"+key]=x
    result["identical_ratio"]=b["times"]["total"]/a["times"]["total"]
    results=gzread(base/"original/assessment.json.gz")
    for name in ("net","gained","lost","net_low"):
        result["cut_"+name]=results["pairs"]["levels"][-1][name]
        for cap,data in results["pairs"]["budgets"].items():
            result[f"cap_{cap}_{name}"]=data[name]
    for name in ("gain_multi","gain_single","gain_low","half_over_mixed","half_over_mixed_multi",
                 "half_over_mixed_single","mixed_total","ranged_total","uniform_total","coupled_total"):
        result["old_"+name]=results["policies"]["signal"]["levels"][-1][name]
    for label in ("H","N","S","F","H_absolute","N_no_focus","N_add_symmetric","N_relative",
                  "H_or_N","P","H_opt","F_three"):
        stats=prior["trigger"]["scores"].get(label,{})
        for attr in ("net","net_first_multi","more_than_H","lost_vs_H"):
            result[label+"_"+attr]=stats.get(attr,0)
    for label in ("H_opt","S","F"):
        for key in ("strict_exact","strict_tick","turns"):
            result[label+"_"+key]=prior["trigger"]["events"].get(label+"_"+key,0)
    require(result["H"]==result["H_net"],"same-tree H tally")
    geom=gzread(base/"original/capacity.gz")
    for k0 in ("nested","nested3","two","two_inputs","mixed","mixed_active_nested","envelope_exact"):
        result["geometry_"+k0]=geom["geometry"][k0]
    for k0 in ("added_vs_whole","added_vs_feasible_k1","conditional_total","boxes_at_saturation"):
        result["geometry_"+k0]=geom["global_coverage"][k0]
    for scope in ("choice","conflict","three","two"):
        obj=geom["by_root"][scope]
        result[scope+"_roots"]=obj["roots"]
        for arm in ("lower","upper","competitive","greedy","fixed"):
            for i in range(1,5):result[f"{scope}_{arm}_b{i}"]=obj["curves"][arm][i]
    return result


def prediction_row(row,p):
    return dict(prediction=p,weight_sha256=row["weights"],
                **{k:row[k] for k in ("strict","signal_H","signal_F4","middle_H","frontier","prior","low")})


def tabulate(rows,with_time):
    def col(k):return [r[k] for r in rows]
    n=len(rows)
    out=dict(n=n,shape=rows[0]["shape"])
    average={}
    sums={}
    for key in rows[0]:
        if key in ("seed","weights","shape"):continue
        if key.endswith(("_s","_bytes","_mib","_pp","_ratio")) or "_time_" in key or key.startswith("timed_"):
            average[key]=summarize(col(key))
        else:
            require(all(type(a) is int for a in col(key)),"integer count "+key)
            sums[key]=sum(col(key))
    compare={}
    for left,right in (("adaptive_full","natural_full"),("adaptive_2","natural_2"),
                       ("adaptive_1","natural_1"),("adaptive_0","natural_0"),
                       ("natural_joint","natural_separate"),("mechanism_joint","mechanism_separate"),
                       ("natural_joint","natural_coarse_joint"),("mechanism_joint","natural_joint")):
        values=[x[left]-x[right] for x in rows]
        compare[left+"_vs_"+right]=dict(net=sum(values),wins=sum(x>0 for x in values),
            ties=values.count(0),losses=sum(x<0 for x in values),at_least_point1=sum(
            1000*z>=r["domain"] for z,r in zip(values,rows,strict=True)),
            pp=summarize([100*x/r["domain"] for x,r in zip(values,rows,strict=True)]))
    if "frontier" in rows[0]:
        for label in ("split","H","frontier_gain","shortfall","legacy_full_input_gain","legacy_refine_input_gain"):
            compare[label]=dict(net=sums[label],wins=sum(z>0 for z in col(label)),ties=col(label).count(0),
                   losses=sum(z<0 for z in col(label)),count=summarize(col(label)))
    out.update(counts=sums,estimates=average,difference=compare)
    return out

def send(path,raw):
    if path.exists():require(path.read_bytes()==raw,"analysis drift at "+str(path))
    else:write(path,raw)


def report(done=True):
    from .freeze import verify
    from .schedule import proof_plan
    plan=verify()
    background()
    statuses=read(OUT/"measurement.json")
    eligible=proof_plan(plan)
    output=OUT/("report" if done else "before_timing")
    output.mkdir(exist_ok=True)
    populations={name:[] for name,n in SIZES}
    forecasts=[]
    isolation=[]
    missing=[]
    timed=OUT/"timing"
    ready=read(timed/"complete.json") if done else []
    hit=0
    for trained,closed in zip(eligible,statuses["records"],strict=True):
        row=trained["entry"]
        require(row==closed["entry"],"model roster mismatch")
        shape=row["shape"]
        base=folder(OUT/"proof",row)
        if closed["status"]!="passed":
            missing.append(closed)
            continue
        require(closed["audit"]==digest(base/"audit.json"),"audit identity")
        a=read(base/"audit.json")
        require(not a["dry"] and a["entry"]==row and a["weights"]==
                read(folder(TRAIN,row)/"training.json")["weights"],"test provenance")
        require(all(digest(base/f)==d for f,d in a["digests"].items()),"artifact changed")
        if done and shape in ("4-64","5-64"):
            stamp=ready[hit]
            hit+=1
            require(stamp["entry"]==row and stamp["record"]==digest(folder(timed,row)/"closed.json"),
                    "timing receipt")
        d=detail(row,base,a,done,timed)
        populations[shape].append(d)
        if shape=="4-64":
            p=read(folder(TRAIN,row)/"prediction.json")
            require(signature(p)==read(base/"evidence.json")["prediction"],"prediction changed")
            forecasts.append(prediction_row(d,p))
            isolation.append(gzread(base/"original"/"controls.gz"))
    require(hit==len(ready),"extra timings")
    full={}
    for name,data in populations.items():
        if data:
            full[name]=tabulate(data,done)
            send(output/(name+".csv"),csv_bytes(data))
    s4=populations["4-64"]
    s5=populations["5-64"]
    tests={}
    if done and s4 and s5:
        # Strict sign wins at each cutoff. Ties do not count as favorable.
        tests=adjust({
            "identical_signal_tree":primary([r["identical_ratio"] for r in s4],dict(SIZES)["4-64"],.8,"below","median"),
            "versus_optimized_F0":primary([r["timed_ratio"] for r in s4],dict(SIZES)["4-64"],1.,"below","median"),
            "higher_coverage_5":primary([r["choice_pp"] for r in s5],dict(SIZES)["5-64"],.1,"above","mean")})
    if forecasts:
        p7=model.evaluate(forecasts)
        send(output/"forecast.json",wire(p7))
        send(output/"numerical.json",wire(isolation_audit.summarize(isolation)))
    payload=dict(eligible=len(eligible),measured=sum(map(len,populations.values())),missing=missing,
                 include_timing=done,tests=tests,cohorts=full)
    send(output/"summary.json",wire(payload))
    for name,t in full.items():
        print(name,t["n"],t["estimates"]["choice_pp"]["mean"],t["counts"].get("failed"),
              t["estimates"].get("timed_ratio",{}).get("median"))
    print("primary",tests)
    return payload


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--before-timing",action="store_true")
    opts=parser.parse_args()
    report(not opts.before_timing)
