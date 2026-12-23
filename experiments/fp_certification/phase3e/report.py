"""Frozen paired comparisons. No grouping or F0 modelling occurs in this module."""
from collections import Counter
from statistics import median
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .worker import ROOT,DOMAIN,frozen,read,require,EXPECTED,POLICIES
from ..phase3d2 import lock

SAMPLES=10000
SEED=20261222
CAPS=(4096,16384,32768)
PARTS=("official","independent148","development","prospective")


def fraction(x,n):
    return x/n if n else None


def pct(x,n):
    return 100*x/n if n else None


def write_table(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def read_model(folder):
    base=dict(cohort=folder.parent.name,seed=int(folder.name),domain=DOMAIN)
    if (folder/"quarantine.json").exists():
        q=read(folder/"quarantine.json")
        return dict(base,status="isolated",exception=q.get("kind","isolation")),None
    if not (folder/"complete.json").exists():
        return dict(base,status="pending"),None
    proof=read(folder/"complete.json")
    r=read(folder/"assessment.json")
    seal=read(folder/"seal.json")
    truth=read(folder/"truth.json")
    checked=read(folder/"sealed.json")
    timing=read(folder/"warm.json")
    require(r["domain"]==DOMAIN and r["false_accepted"]==0 and seal["version"]==EXPECTED,"unvalidated")
    require(r["weight_sha256"]==truth["weight_sha256"]==seal["production"]["weights"],"wrong weights")
    require(checked["wall_s"]<=300 and checked["peak_bytes"]<=4*1024**3,"budget")
    a=r["policies"]["signal"]["levels"][4]
    b=r["policies"]["middle"]["levels"][4]
    pair=r["pairs"]["levels"][4]
    require(a["half_total"]-b["half_total"]==pair["net"] and a["gain"]==a["half_total"]-a["base_total"],"pair")
    row=dict(base,status="complete",weight_sha256=r["weight_sha256"],strict=r["strict"],failed=r["failed"],
             ties=truth["ties"],argmax_correct=truth["correct"],low=r["low"],prior=r["prior"],
             prior_low=r["prior_low"],residual=r["residual"],roots=r["roots"],false_accepted=r["false_accepted"],
             signal_H=a["half_total"],signal_F4=a["base_total"],middle_H=b["half_total"],middle_F4=b["base_total"],
             signal_coverage_pct=pct(a["half_total"],DOMAIN),strict_pct=pct(r["strict"],DOMAIN),
             remaining=a["half_missed"],signal_H_low=a["half_low"],signal_F4_low=a["base_low"],
             middle_H_low=b["half_low"],middle_F4_low=b["base_low"],diff_split=pair["net"],diff_H=a["gain"],
             split_net_pp=pair["net_pp"],H_net_pp=a["gain_pp"],split_gain=pair["gained"],split_loss=pair["lost"],
             split_gain_multi=pair["gained_multi"],split_gain_single=pair["gained_single"],
             split_loss_multi=pair["lost_multi"],split_loss_single=pair["lost_single"],
             H_gain_multi=a["gain_multi"],H_gain_single=a["gain_single"],
             diff_split_low=pair["net_low"],diff_H_low=a["gain_low"],
             split_low_pp=pair["net_low_pp"],H_low_pp=a["gain_low_pp"],
             split_reduction=fraction(pair["net"],b["half_missed"]),H_reduction=a["missed_reduction"],
             split_low_reduction=fraction(pair["net_low"],r["low"]-b["half_low"]),
             H_low_reduction=a["missed_reduction_low"],
             radius_only=a["half_over_mixed"],radius_only_multi=a["half_over_mixed_multi"],
             radius_only_single=a["half_over_mixed_single"],radius_only_low=a["half_over_mixed_low"],
             radius_pp=pct(a["half_over_mixed"],DOMAIN),proof_wall_s=checked["wall_s"],proof_cpu_s=checked["process_s"],
             audit_s=r["assessment_s"],f0_wall_s=truth["seconds"],f0_scan_s=truth["scan_s"],
             production_s=seal["production"]["wall_s"],replay_s=seal["replay"]["wall_s"],
             peak_MiB=proof["peak_bytes"]/2**20, proof_peak_MiB=checked["peak_bytes"]/2**20,
             n_exp=seal["production"]["common"]["exp_pairs"],
             original_groups=seal["production"]["common"]["inside_groups"],
             initial_branches=seal["production"]["common"]["initial_branches"],
             common_windows=sum(z["windows"] for z in seal["production"]["common"]["levels"]),
             common_branches=sum(z["branches"] for z in seal["production"]["common"]["levels"]),
             source_receipt=lock.digest(folder/"complete.json"))
    for key in ("calls","rivals","exact_positive","exact_zero","exact_negative","exact_rival_visits","distinct_checks"):
        row["checked_"+key]=r["exact"][key]
    for policy in POLICIES:
        layers=r["policies"][policy]["levels"]
        end=layers[-1]
        opposite="middle" if policy=="signal" else "signal"
        hot=timing["tests"][policy][1:]
        require(len(hot)==5,"missing hot repetitions")
        row.update({policy+"_"+k:end[k] for k in ("uniform_total","coupled_total","ranged_total","mixed_total",
                    "uniform_gain","coupled_gain","ranged_gain","mixed_gain","mixed_gain_multi","mixed_gain_single",
                    "base_single","half_single","half_multi")})
        row[policy+"_added_cells"]=sum(l["groups"] for l in layers)
        row[policy+"_projection_only"]=r["exact"]["policies"][policy]["projection_only"]
        row[policy+"_hot_s"]=median(z["wall_s"] for z in hot)
        row[policy+"_hot_H_s"]=median(z["half_s"] for z in hot)
        for stage in ("production","replay"):
            rec=seal[stage]
            row[policy+"_"+stage+"_s"]=rec["shared_s"]+rec["policies"][policy]["own_s"]
        row[policy+"_branches"]=row[policy+"_added_cells"]+row["initial_branches"]+row["common_branches"]
        row[policy+"_rivals"]=63*row[policy+"_branches"]
        row[policy+"_half_calls"]=sum(x["half_calls"] for x in layers)
        row[policy+"_half_rivals"]=sum(x["half_rivals"] for x in layers)
        # Full shared charges, including compilation, reads and writes.
        row[policy+"_charged_s"]=checked["wall_s"]-sum(seal[stage]["policies"][opposite]["own_s"]
                                                        for stage in ("production","replay"))
        row[policy+"_archive_bytes"]=seal["production"]["policies"][policy]["bytes"]+seal["production"]["root"]["bytes"]
    row.update(hot_ratio=fraction(row["signal_hot_s"],row["middle_hot_s"]),
               charged_ratio=fraction(row["signal_charged_s"],row["middle_charged_s"]),
               same_set=pair["gained"]==0 and pair["lost"]==0)
    return row,r


def curve_row(s,r,key,index):
    stats={m:r["policies"][m][key][index] for m in POLICIES}
    pair=r["pairs"][key][index]
    result=dict(cohort=s["cohort"],seed=s["seed"],type=key,limit=index,strict=s["strict"],low=s["low"],prior=s["prior"])
    for p,a in stats.items():
        result.update({p+"_"+k:v for k,v in a.items() if not isinstance(v,(dict,list))})
    result.update({"paired_"+k:v for k,v in pair.items() if not isinstance(v,dict)})
    return result


def values(a):
    a=[float(x) for x in a if x is not None]
    if not a:
        return dict(n=0,mean=None,median=None,min=None,max=None)
    return dict(n=len(a),mean=float(np.mean(a)),median=median(a),min=min(a),max=max(a),
                p05=float(np.percentile(a,5)),p95=float(np.percentile(a,95)))


def comparison(a,idx=None):
    arr=np.array([float(x) if x is not None else np.nan for x in a])
    valid=arr[np.isfinite(arr)]
    metric=values(a)
    metric.update(undefined=len(a)-len(valid),positive=int((valid>0).sum()),zero=int((valid==0).sum()),
                  negative=int((valid<0).sum()))
    if idx is not None and len(valid):
        # Resample the same models, preserving pairs and undefined denominators.
        selection=arr[idx]
        n=np.isfinite(selection).sum(axis=1)
        av=np.nansum(selection,axis=1)[n>0]/n[n>0]
        metric.update(ci95=np.percentile(av,[2.5,97.5],method="linear").tolist(),
                      bootstrap_defined=len(av))
    return metric


def group(records,bootstrap=False):
    ok=[x for x in records if x["status"]=="complete"]
    n=len(ok)
    total=len(records)*DOMAIN
    if not ok:
        return dict(planned=len(records),complete=0,full_bound_pct=0.)
    def count(name):
        return sum(x[name] for x in ok)
    keys=("domain","strict","failed","ties","low","prior","prior_low","signal_H","signal_F4","middle_H",
          "middle_F4","signal_H_low","signal_F4_low","middle_H_low","middle_F4_low","remaining",
          "diff_split","diff_H","split_gain","split_loss","split_gain_multi","split_loss_multi",
          "split_gain_single","split_loss_single","H_gain_multi","H_gain_single","diff_split_low","diff_H_low",
          "radius_only","radius_only_multi","radius_only_single","radius_only_low","false_accepted",
          "checked_calls","checked_rivals","checked_exact_positive","checked_exact_zero","checked_exact_negative",
          "checked_exact_rival_visits","checked_distinct_checks","signal_projection_only","middle_projection_only")
    amounts={name:count(name) for name in keys}
    for p in POLICIES:
        for suffix in ("added_cells","archive_bytes","branches","rivals","half_calls","half_rivals",
                       "uniform_gain","coupled_gain","ranged_gain","mixed_gain",
                       "mixed_gain_multi","mixed_gain_single","base_single","half_single","half_multi"):
            amounts[p+"_"+suffix]=count(p+"_"+suffix)
    indices=np.random.Generator(np.random.PCG64(SEED)).integers(0,n,size=(SAMPLES,n)) if bootstrap else None
    cov={key:pct(amounts[key],total) for key in ("prior","middle_F4","middle_H","signal_F4","signal_H")}
    metrics={k:comparison([x[k] for x in ok],indices) for k in
             ("split_net_pp","H_net_pp","split_low_pp","H_low_pp","split_reduction","H_reduction",
              "split_low_reduction","H_low_reduction","radius_pp","signal_coverage_pct","strict_pct")}
    timing={k:values([r[k] for r in ok]) for k in
            ("proof_wall_s","proof_cpu_s","production_s","replay_s","f0_wall_s","f0_scan_s","audit_s","peak_MiB",
             "proof_peak_MiB","middle_hot_s","signal_hot_s","middle_hot_H_s","signal_hot_H_s","hot_ratio",
             "middle_charged_s","signal_charged_s","charged_ratio","signal_archive_bytes","middle_archive_bytes",
             "middle_production_s","signal_production_s","middle_replay_s","signal_replay_s",
             "common_windows","initial_branches","common_branches","signal_added_cells","middle_added_cells",
             "checked_calls","checked_rivals")}
    timing["same_set_charged_ratio"]=values([r["charged_ratio"] for r in ok if r["same_set"]])
    return dict(planned=len(records),complete=n,missing=len(records)-n,totals=amounts,full_coverage_pct=cov,
                complete_coverage_pct=pct(amounts["signal_H"],amounts["domain"]),
                strict_pct=pct(amounts["strict"],amounts["domain"]),
                pooled_signal_low_pct=pct(amounts["signal_H_low"], amounts["low"]),
                low_undefined=sum(x["low"]==0 for x in ok),metrics=metrics,timing=timing)


def curve_summary(rows,label,cohort):
    output=[]
    for key,points in (("levels",range(5)),("budgets",CAPS)):
        for point in points:
            sub=[r for r in rows if r["cohort"]==cohort and r["type"]==key and int(r["limit"])==point]
            if label in ("independent148","development"):
                sub=[r for r in sub if (r["seed"] in (123,17194,1951))==(label=="development")]
            agg=dict(cohort=label,type=key,limit=point,n=len(sub))
            fields="strict low prior"
            names=fields.split()
            for m in POLICIES:
                names.extend(f"{m}_{n}" for n in
                       ("base_total","half_total","half_low","base_low","gain","gain_low",
                        "gain_multi","gain_single","half_over_mixed","half_over_mixed_multi",
                        "uniform_total","coupled_total","ranged_total","mixed_total"))
                names.extend(f"{m}_{n}" for n in (("groups","half_calls","half_rivals") if key=="levels"
                                                   else ("windows","initial_groups")))
            names.extend("paired_"+n for n in
                         ("gained","lost","net","gained_low","lost_low","net_low","gained_multi","lost_multi"))
            for name in names:
                agg[name]=sum(r[name] for r in sub)
            output.append(agg)
    return output


def decisions(results):
    public=results["official"]
    new=results["prospective"]
    output={}
    for tag in ("split","H"):
        field=tag+"_net_pp"
        pp=new["metrics"][field]
        reduced=new["metrics"][tag+"_reduction"]
        clean=all(p["missing"]==0 and not p["totals"]["false_accepted"] for p in (public,new))
        consistent=clean and pp["ci95"][0]>0 and public["metrics"][field]["mean"]>0
        output[tag]=dict(reproducible=consistent,prospective_ci_lower_positive=pp["ci95"][0]>0,
                 public_direction_positive=public["metrics"][field]["mean"]>0,
                 complete_and_no_observed_errors=clean,
                 practical=bool(consistent and (pp["mean"]>=0.1 or
                                 (reduced["mean"] is not None and reduced["mean"]>=0.25))))
    return output


def collect(partial=False):
    plan=frozen()
    matrix=[]
    rows=[]
    first=[]
    for name in ("official","prospective"):
        for s in plan[name]:
            row,a=read_model(ROOT/name/str(s))
            matrix.append(row)
            if a is None:
                if not partial:
                    require(row["status"]!="pending","incomplete queue")
                continue
            for key,points in (("levels",range(5)),("budgets",map(str,CAPS))):
                for point in points:
                    rows.append(curve_row(row,a,key,point))
                    for p in POLICIES:
                        r=a["policies"][p][key][point]
                        for field in ("base","half","gain"):
                            for size,n in r[field+"_by_size"].items():
                                first.append(dict(cohort=name,seed=s,type=key,limit=point,policy=p,
                                                  group=field,size=int(size),inputs=n))
                    for field in ("gained","lost"):
                        for size,n in a["pairs"][key][point][field+"_by_size"].items():
                            first.append(dict(cohort=name,seed=s,type=key,limit=point,policy="signal_minus_middle",
                                              group=field,size=int(size),inputs=n))
    selections=dict(official=[r for r in matrix if r["cohort"]=="official"],
                    prospective=[r for r in matrix if r["cohort"]=="prospective"])
    selections["development"]=[r for r in selections["official"] if r["seed"] in plan["development"]]
    selections["independent148"]=[r for r in selections["official"] if r["seed"] not in plan["development"]]
    stats={k:group(selections[k],k=="prospective") for k in PARTS}
    graphics=[x for label in PARTS for x in curve_summary(rows,label,"prospective" if label=="prospective" else "official")]
    doc=dict(frozen=EXPECTED,seed=SEED,bootstrap_samples=SAMPLES,resampling="PCG64; paired models; linear percentile 2.5 and 97.5",
             report_sha256=lock.digest(Path(__file__)),cohorts=stats)
    if stats["prospective"]["complete"] and stats["official"]["complete"]:
        doc["criteria"]=decisions(stats)
    return doc,matrix,rows,graphics,first


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--output",type=Path,default=ROOT.parent/"report")
    p=parser.parse_args()
    doc,matrix,rows,curves,sizes=collect(p.partial)
    if not p.partial:
        p.output.mkdir(parents=True,exist_ok=True)
        for filename,contents in (("models",matrix),("detail",rows),("curves",curves),("first_sizes",sizes)):
            write_table(p.output/(filename+".csv"),contents)
        (p.output/"summary.json").write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for k,obj in doc["cohorts"].items():
        if obj["complete"]:
            print(k,obj["complete"],obj["complete_coverage_pct"],obj["totals"]["diff_split"],
                  obj["totals"]["diff_H"],obj["totals"]["false_accepted"])
    if "criteria" in doc:
        print(doc["criteria"])


if __name__=="__main__":
    main()
