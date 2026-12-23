"""Reopen bound artifacts, verify every recorded identifier, then publish exact counts."""
import argparse
from collections import Counter
from hashlib import sha256
import csv
import gzip
from io import BytesIO, StringIO
import json
from math import comb
from pathlib import Path
import statistics

import numpy as np

from ...phase3c.checker import require, GRAPH
from ..scale.certificate import unpack
from . import engine as e
from .run import raw, SCALE, OUT, ARCHIVE, OLD
from .calibration import write


def checked(path, meta):
    require(path.stat().st_size == meta["bytes"], "archive size")
    data = gzip.decompress(raw(path,meta["sha256"]))
    arr = np.load(BytesIO(data),allow_pickle=False)
    require(arr.dtype.str == meta["dtype"] and arr.dtype == np.uint32 and
            list(arr.shape)==meta["shape"] and sha256(arr).hexdigest()==meta["raw"],"array binding")
    return arr


def load_failed(panel,seed):
    require(panel in ("official","prospective","five") and type(seed) is int, "scope")
    base = OUT/panel/str(seed)
    row=json.loads((base/"checked.json").read_bytes())
    ids=checked(base/"failed.npy.gz",row["failed_archive"])
    require(ids.ndim==1 and len(ids)==row["failed"] and
            (not len(ids) or (int(ids[-1])<row["domain"] and np.all(ids[:-1]<ids[1:]))), "ID range")
    return ids


def independent_groups(row,extra,base,ids):
    folder=SCALE/extra["shape"]/str(row["seed"])
    cert=raw(folder/"certificate.gz",extra["certificate"])
    seal=json.loads(raw(folder/"seal.json",extra["seal"]))
    head=dict(seal["header"])
    del head["scores"]
    require(head["source"]==extra["weight"] and head["weights"]==row["weight"],"wrong model")
    h,orders,flags=unpack(cert,head)
    require(h==seal["header"],"recorded header")
    k,v,d=h["shape"]
    histogram=checked(base/"histogram.npy.gz",row["group_archive"])
    require(histogram.shape==flags.shape,"group dimensions")
    # Rebuild the inverse ranking by sorting instead of the originating loop.
    # A padding sentinel in order[].map(m) is outside 0..m-1 by construction.
    for p in (0,1):
        map_rank = np.zeros((v,v,v),np.int16)
        for m in range(1,v):
            order=orders[p,:m+1,m,:m]
            require(np.all(np.sort(order,axis=-1)==np.arange(m)),"permutation")
            map_rank[:m+1,m,:m]=np.argsort(order,axis=-1)+1
        counts = np.zeros(v*v*k*v, np.int64)
        for start in range(0,len(ids),200000):
            part=ids[start:start+200000].astype(np.int64)
            pt=np.asarray(np.unravel_index(part,(v,)*k))
            q,m=pt[-1],np.max(pt,axis=0)
            cnt=k-1-np.sum(pt[:-1]==m,axis=0)
            lim=np.max(np.stack([map_rank[q,m,a] for a in pt[:-1]]),axis=0)
            key=np.ravel_multi_index((q,m,cnt,lim),(v,v,k,v))
            counts += np.bincount(key,minlength=len(counts))
        counts=counts.reshape(v,v,k,v)
        counts[:,:,1:,0]=counts[:,:,1:,1:].sum(axis=-1)
        require(np.array_equal(counts,histogram[p]), "failure bins")
        require(not np.any((flags[p]>=3)&(counts>0)),"failed in positive group")
    require(row["archived"]["strict"]==row["strict"] and row["archived"]["false_accept"]==0,
            "direct ID audit")
    for policy in ("coarse","natural","mechanism"):
        group=row["groups"][policy]
        for method in ("joint","separate"):
            r=group[method]
            method_key=("coarse_" if policy=="coarse" else "")+method
            expected=seal["natural" if policy=="coarse" else policy]["counts"][method_key]
            require(r["false_accept"]==0 and r["failed"]==len(ids) and r["certified"]==expected and
                    r["certified"]+r["unproved"]==row["domain"] and
                    r["unproved"]==r["unproved_strict"]+r["failed"] and
                    r["groups"]==sum(r[n] for n in ("proved_groups","unproved_all_strict_groups",
                                                    "mixed_groups","all_failed_groups")),"coverage accounting")
    return seal["times"]["total"]


def verify_all():
    done=json.loads((OUT/"complete.json").read_bytes())
    design=json.loads(raw(OUT/"plan.json",done["plan"]))
    build=json.loads(raw(OUT/"build.json",done["build"]))
    require(design["archive"]==ARCHIVE and design["sources"]["strict.cpp"]==build["build"]["source"] and
            design["sources"]["engine.py"]==build["build"]["driver"],"wrong build")
    for p,v in design["sources"].items():
        require(e.digest(e.HERE/p)==v, "code drift "+p)
    release=json.loads(raw(OLD/"release.json",ARCHIVE))
    configs={(a["cohort"],a["seed"]):a for a in done["results"]}
    require(len(configs)==len(done["results"])==len(design["jobs"])==193, "roster")
    rows=[]
    for panel,seed in design["jobs"]:
        base=OUT/panel/str(seed)
        record=configs[panel,seed]
        row=json.loads(raw(base/"checked.json",record["checked"]))
        ids=load_failed(panel,seed)
        k=5 if panel=="five" else 4
        require(row["cohort"]==panel and row["seed"]==seed and row["domain"]==64**k and
                row["graph"]==GRAPH and row["shape"]==[k,64,32] and row["strict_only"] and
                row["strict"]+len(ids)==row["domain"] and row["variant"]==design["variant"] and
                row["peak_bytes"]<design["peak_limit"] and
                row["strict_wrong"]+row["target_ties"]==len(ids),"F0 census")
        if panel!="five":
            name=f"results/{panel}/{seed}/fail.npy"
            old=np.load(BytesIO(raw(OLD/name,release["sha256"][name])),allow_pickle=False)
            require(row["old_F0_exact"] and np.array_equal(old,ids),"old reference")
        if "groups" in row:
            extra=design["selection"][f"{k}-64-{seed}"]
            row["scale_total_s"]=independent_groups(row,extra,base,ids)
            require(row["independent"]["exp_checked"]==row["exponent_slots"],"MPFR sweep")
        rows.append(row)
    return rows,done


def group_sum(rows,policy,method):
    data=Counter()
    for a in rows:
        data.update(a["groups"][policy][method])
    data["unproved_pure_strict"]=data["unproved_strict"]-data["mixed_strict"]
    return dict(data)


def totals(rows):
    out=dict(models=len(rows))
    for key in ("domain","strict","failed","target_ties","strict_wrong","mpfr_fallbacks",
                "exponent_slots","elapsed_s","load_s","save_replay_s","cpu_s"):
        out[key]=sum(r[key] for r in rows)
    out["peak_bytes"]=max(x["peak_bytes"] for x in rows)
    out["median_s"]=statistics.median(x["elapsed_s"] for x in rows)
    out["min_s"]=min(x["elapsed_s"] for x in rows)
    out["max_s"]=max(x["elapsed_s"] for x in rows)
    out["failed_gzip_bytes"]=sum(x["failed_archive"]["bytes"] for x in rows)
    out["checks"]={k:sum(r["independent"].get(k,0) for r in rows)
                   for k in ("exp_checked","front","id_probes","logits")}
    if all("groups" in r for r in rows):
        out["groups"]={p:{method:group_sum(rows,p,method) for method in ("joint","separate")}
                       for p in ("coarse","natural","mechanism")}
        changes=[r["groups"]["mechanism"]["joint"]["certified"]-
                 r["groups"]["natural"]["joint"]["certified"] for r in rows]
        out["mechanism_minus_natural"]=dict(total=sum(changes),win=sum(x>0 for x in changes),
                                             lose=sum(x<0 for x in changes),tie=changes.count(0))
        out["historical_scale_s"]=sum(r["scale_total_s"] for r in rows)
    return out


def table(rows):
    result=[]
    for r in rows:
        data={k:r[k] for k in ("cohort","seed","domain","strict","failed","target_ties",
            "strict_wrong","elapsed_s","cpu_s","load_s","save_replay_s","peak_bytes","exponent_slots",
            "mpfr_fallbacks")}
        data.update({k+"_s":v for k,v in r["timing"].items()})
        data.update(old_F0_exact=r.get("old_F0_exact"),extra_low=r.get("low_count"),
                    extra_low_s=r.get("low_replay_s"),group_audit_s=r.get("group_audit_s"),
                    historical_scale_s=r.get("scale_total_s"),failed_raw_sha256=r["failed_archive"]["raw"],
                    failed_gzip_bytes=r["failed_archive"]["bytes"])
        for p in ("coarse","natural","mechanism"):
            values=r.get("groups",{}).get(p,{}).get("joint",{})
            for k in ("certified","unproved_strict","mixed_strict","mixed_groups",
                      "unproved_all_strict_groups","all_failed_groups","false_accept"):
                data[p+"_"+k]=values.get(k)
        result.append(data)
    output=StringIO(newline="")
    writer=csv.DictWriter(output,fieldnames=list(result[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    return output.getvalue().encode("utf8")


def aggregate(save=False):
    rows,done=verify_all()
    cohorts={k:[r for r in rows if r["cohort"]==k] for k in ("five","official","prospective")}
    cohorts["all_K4"]=cohorts["official"]+cohorts["prospective"]
    cohorts["four_scale"]= [r for r in cohorts["official"] if "groups" in r]
    require(len(cohorts["five"])==len(cohorts["four_scale"])==10 and
            len(cohorts["official"])==151 and len(cohorts["prospective"])==32,"cohort counts")
    payload=table(rows)
    report=dict(archive=e.digest(OUT/"complete.json"),driver=e.digest(__file__),
                csv=sha256(payload).hexdigest(),wall_s=done["wall_s"],
                groups={name:totals(items) for name,items in cohorts.items()})
    csv_path=OUT/"models.csv"
    if save:
        with csv_path.open("xb") as f: f.write(payload)
        write(OUT/"summary.json",report)
    require(csv_path.read_bytes()==payload and json.loads((OUT/"summary.json").read_bytes())==report,
            "result archive drift")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    print(json.dumps(aggregate(args.write),indent=2))
