"""Retrospective diagnostic on the 183 sealed 3E runs.

No labels or H decisions enter certificate selection. Recover the residual
geometry only, reconstruct the directed integer edge table from weights,
seal the F4 decision within this process, then compare against F0.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path
from time import perf_counter
import platform

import numpy as np
import psutil

from experiments.fp_certification.phase3c.checker import load_official, require, OLD
from experiments.fp_certification.phase3d.coeff import coefficients
from experiments.fp_certification.phase3d2 import cells,fresh
from experiments.fp_certification.phase3d2.experiment import wire
from .frontier import solve, _chains
from .sandwich import envelope
from .sequence import stream, _solve_order


HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parents[1]/"phase3e"
RELEASE="6f5208411367ea015c08638277be592757b7a8aeb7299fd99eee80ace627b1ac"
OLD3=HERE.parents[1]/"phase3d2"
SELF=("survey.py","frontier.py","sequence.py","sandwich.py")
DEVELOPMENT=(123,17194,1951)
TEST=(1,2,3,4)
T=16


def _hash(data):
    return sha256(data).hexdigest()


def _read(path,digest):
    raw=path.read_bytes()
    require(_hash(raw)==digest, "artifact digest mismatch "+str(path))
    return raw


def verify_sources():
    a=json.loads(_read(ARCHIVE/"release.json",RELEASE))
    config=json.loads(_read(OLD3/"freeze.json",a["snapshot"]))
    for name,digest in config["sources"].items():
        _read(OLD3/name,digest)
    return a,config


def _load(panel,seed,release):
    pref=f"results/{panel}/{seed}/"
    remaining=gzip.decompress(_read(ARCHIVE/pref/"root.json.gz",release["sha256"][pref+"root.json.gz"]))
    doc=json.loads(remaining)
    if panel=="official":
        w=load_official(seed)
        path=OLD/f"models/4-64-{seed}.npz"
    else:
        path=ARCHIVE/pref/"model.npz"
        _read(path,release["sha256"][pref+"model.npz"])
        w=fresh.external(path)
    require(doc["seed"]==seed and doc["cohort"]==panel and doc["weights"]==_hash(path.read_bytes()) and
            doc["normalized"]==_hash(wire(w)), "wrong weight or domain")
    roots=doc["roots"]
    require(sum(r[3] for r in roots)+doc["prior"]==64**4, "bad domain")
    return roots,w,doc["weights"],_hash(remaining)


def _prepare(roots,w):
    c=coefficients(w,44)
    for name in ("a","b"):
        require(-128*cells.Q<=c[name].min() and c[name].max()<=128*cells.Q,"signal range")
    for name in ("C","E"):
        require(0<=c[name].min() and c[name].max()<=cells.Q,"loss range")
    bundle=[]
    unique={}
    for i,axes,q,m,M in fresh.all_cells(roots,c["scores"]):
        keys=[[unique.setdefault((q,m,M,t,val),len(unique)) for val in axis] for t,axis in enumerate(axes)]
        bundle.append((i,axes,keys,m))
    if bundle:
        table,_=cells.edge_table(list(unique),c)
    else:
        table=np.zeros((0,64),np.int64)
    require(sum(prod(map(len,ax)) for _,ax,_,_ in bundle)==sum(g[3] for g in roots),"lost members")
    return bundle,table,len(unique)


def _id(x):
    a,b,c,q=x
    return ((a*64+b)*64+c)*64+q


def _at(seq,i):
    return seq[min(i,len(seq)-1)]


def _pair(cell,edge):
    root,axes,ids,m=cell
    free=[t for t,r in enumerate(ids) if len(r)>1]
    require(len(free)==2,"expected two free axes")
    i,j=free
    rest=edge[[r[0] for t,r in enumerate(ids) if t not in free]].sum(axis=0)
    a=np.delete(edge[ids[i]]+rest,m,axis=1)
    b=np.delete(edge[ids[j]],m,axis=1)
    return (i,j),a,b


def _profile(bundle,edge):
    total=Counter()
    histograms={name:Counter() for name in ("width","mixed_corners","corners","active","mixed_active",
                                           "size","free","empties","active_rows")}
    minimum=None
    min_greedy=None
    entries=[]
    flat=[]
    worst=None
    start=perf_counter()
    for index,cell in enumerate(bundle):
        root,axes,ids,m=cell
        size=prod(map(len,axes))
        free=[p for p,axis in enumerate(axes) if len(axis)>1]
        label=len(free)
        histograms["free"][label]+=1
        total["inputs"]+=size
        total["cells"]+=1
        total[f"inputs_{label}"]+=size
        if label<=1:
            i=free[0] if free else 0
            rest=edge[[r[0] for t,r in enumerate(ids) if t!=i]].sum(axis=0)
            rows=np.delete(edge[ids[i]]+rest,m,axis=1).min(axis=1)
            bits=[int(x>=T) for x in rows]
            flat.append((index,sum(int(b)<<j for j,b in enumerate(bits))))
            total[f"support_{label}"]+=sum(bits)
            total[f"boxes_{label}"]+=int(any(bits))
            continue
        if label>2:
            total["unsupported_cells"]+=1
            continue
        (i,j),a,b=_pair(cell,edge)
        A,B=a.tolist(),b.tolist()
        # Attempt a cheap certificate of the whole frontier before constructing masks.
        band=min((envelope(A,B,T),envelope(B,A,T)),key=lambda t:t["uncertain"])
        total["envelope_exact"]+=band["uncertain"]==0
        total["envelope_gap_mass"]+=band["uncertain"]
        total["band_exact_one"]+=band["lower"][1:2]==band["upper"][1:2]
        cert=solve(A,B,T)
        active=cert["active"]
        support=cert["support"]
        h=cert["all_cost"]
        w=cert["width"]
        rows=cert["rows"]
        relation="all" if support==size else ("zero" if not support else "mixed")
        total["two"]+=1
        total[f"two_{relation}"]+=1
        total[f"inputs_{relation}"]+=size
        total[f"positive_{relation}"]+=support
        total["support_2"]+=support
        total["boxes_2"]+=h
        total["empty_direction"]+=active is None
        total["nested"]+=w<=1
        total["nested_inputs"]+=size*int(w<=1)
        total["non_nested"]+=w>1
        total["nested3"]+=w<=1 and h<=3
        total["multiple_active_nested"]+=int(active is not None and len(active)>1 and w<=1 and relation=="mixed")
        total["mixed_envelope_exact"]+=int(band["uncertain"]==0 and relation=="mixed")
        histograms["width"][w]+=1
        histograms["corners"][h]+=1
        histograms["size"][size]+=1
        histograms["active"][-1 if active is None else len(active)]+=1
        histograms["active_rows"][sum(mask>0 for mask in rows)]+=1
        histograms["empties"][relation]+=1
        if relation=="mixed":
            histograms["mixed_corners"][h]+=1
            histograms["mixed_active"][len(active)]+=1
        # Attach a disjoint prefix solution and search-side approximation witnesses.
        seq=stream(rows)
        require(seq["optimal_curve"]==cert["lower"] and seq["covered"][-1]==support,
                "prefix and budget mismatch")
        for k in TEST:
            low=_at(cert["lower"],k)
            upper=_at(cert["upper"],k)
            covered=_at(seq["covered"],k)
            total[f"lower_{k}"]+=low
            total[f"upper_{k}"]+=upper
            total[f"stream_{k}"]+=covered
            total[f"envelope_lower_{k}"]+=_at(band["lower"],k)
            total[f"envelope_upper_{k}"]+=_at(band["upper"],k)
        if not seq["prefix_perfect"]:
            total["imperfect_prefix"]+=1
        if w==1:
            exact,_,g=_solve_order(_chains(rows)[0],0)
            for budget in range(1,h+1):
                ratio=Fraction(seq["covered"][budget],exact[budget])
                if minimum is None or ratio<minimum:
                    minimum=ratio
                    worst=dict(index=index,budget=budget,ratio=str(ratio),rows=rows)
                greedy=Fraction(g[budget],exact[budget])
                if min_greedy is None or greedy<min_greedy:
                    min_greedy=greedy
            if g!=exact:
                total["greedy_nonoptimal"]+=1
        entries.append(dict(cell=index,root=root,i=i,j=j,support=support,rows=rows,width=w,
                            lower=cert["lower"],upper=cert["upper"],prefix=seq["covered"],
                            positive=seq["positive"],band_gap=band["uncertain"]))
    total["support"]=sum(total[f"support_{j}"] for j in (0,1,2))
    total["boxes"]=sum(total[f"boxes_{j}"] for j in (0,1,2))
    return dict(totals=dict(total),histograms={k:dict(v) for k,v in histograms.items()},
                weakest=worst,weakest_greedy=str(min_greedy) if min_greedy is not None else None,
                search_s=perf_counter()-start),dict(entries=entries,flat=flat)


def _audit(bundle,edge,artifact,panel,seed,release,model_digest):
    """Exhaustively validate the recovered diagram after hashing it.

    This step may materialize atom-wise relations. No such matrix is needed
    by the optimizer or by the positive-rectangle test used in deployment.
    """
    start=perf_counter()
    entries={e["cell"]:e for e in artifact["entries"]}
    flat=dict(artifact["flat"])
    positive=set()
    negative=set()
    rows_two=set()
    total=Counter()
    expected_axes=[]
    for index,(root,axes,ids,m) in enumerate(bundle):
        free=[j for j,a in enumerate(axes) if len(a)>1]
        if len(free)>2:
            raise ArithmeticError("unexpected third variable axis; explicit decomposition required")
        if len(free)==2:
            entry=entries[index]
            require(entry["i"]==free[0] and entry["j"]==free[1],"wrong axis")
            i,j=free
            tests=[edge[axis] for axis in ids]
            cert=set()
            for us,vs in entry["positive"]:
                rect=[ref.copy() for ref in tests]
                rect[i],rect[j]=rect[i][us],rect[j][vs]
                low=sum(row.min(axis=0) for row in rect)
                require(np.delete(low,m).min()>=T,"invalid group")
                for x,y in product(us,vs):
                    require((x,y) not in cert,"duplicate claim")
                    cert.add((x,y))
            for x,y in product(range(len(axes[i])),range(len(axes[j]))):
                good=bool((x,y) in cert)
                require(good==bool((entry["rows"][x]>>y)&1),"decision mask")
                positions=[0]*4
                positions[i],positions[j]=x,y
                row=[axis[idx] for axis,idx in zip(axes,positions,strict=True)]
                vals=[edge[r[idx]] for r,idx in zip(ids,positions,strict=True)]
                actual=bool(np.delete(sum(vals),m).min()>=T)
                require(good==actual,"projected acceptance mismatch")
                number=_id(row)
                require(number not in positive and number not in negative,"duplicate domain")
                (positive if good else negative).add(number)
                rows_two.add(number)
        else:
            pos=free[0] if free else 0
            checked=0
            for k,x in enumerate(product(*axes)):
                good=bool((flat[index]>>k)&1)
                vals=[edge[r[k if j==pos else 0]] for j,r in enumerate(ids)]
                actual=bool(np.delete(sum(vals),m).min()>=T)
                require(good==actual,"one/free verdict")
                number=_id(x)
                require(number not in positive and number not in negative,"duplicate flat domain")
                (positive if good else negative).add(number)
                checked+=1
            require(checked==prod(map(len,axes)),"missing flat member")
        expected_axes.append((root,axes))
    # Validation below joins truth and baseline decisions. Search never reads them.
    pref=f"results/{panel}/{seed}/"
    def archive(name):
        from io import BytesIO
        return BytesIO(_read(ARCHIVE/pref/name,release["sha256"][pref+name]))
    failed=set(np.load(archive("fail.npy"),allow_pickle=False).tolist())
    low=set(np.load(archive("low.npy"),allow_pickle=False).tolist())
    require(failed<=negative and not positive&failed,"failure accepted or lost by geometry")
    total.update(dict(F0_failures=len(failed),F0_positive=len(positive)+len(negative)-len(failed),
                      F4_accepted=len(positive),F4_missed=len(negative-failed),
                      F4_missed_low=len((negative-failed)&low),
                      F4_accepted_low=len(positive&low),two_F4_missed=len((negative-failed)&rows_two),
                      false_accepted=len(failed&positive)))
    for name in ("middle","signal"):
        prior=json.load(gzip.GzipFile(fileobj=archive(name+".json.gz")))
        require(prior["model_sha256"]==model_digest,"prior model")
        proof=set()
        combo=set()
        roots2=[]
        for root,depth,axes,base,augmented,count,trial,g in prior["records"]:
            if not depth:
                roots2.append((root,axes))
            if base or augmented:
                points={_id(x) for x in product(*axes)}
                require(len(points)==count and not points&failed,"bad prior decision")
                if base:
                    proof.update(points)
                if augmented:
                    combo.update(points)
        require(roots2==expected_axes and proof<=positive and proof<=combo,"archive or F4 containment")
        total.update({name+"_base":len(proof),name+"_combo":len(combo),
                      name+"_F4_gain":len(positive-proof),name+"_two_F4_gain":len((positive-proof)&rows_two),
                      name+"_union_gain":len(positive-combo),
                      name+"_two_union_gain":len((positive-combo)&rows_two),
                      name+"_union_gain_low":len((positive-combo)&low),
                      name+"_combo_only":len(combo-positive),
                      name+"_unresolved":len(negative-combo-failed)})
    return dict(total),perf_counter()-start


def run(job):
    panel,seed,dest=job
    tic=perf_counter()
    release,_=verify_sources()
    roots,w,archive_hash,roots_hash=_load(panel,seed,release)
    loaded=perf_counter()
    bundle,edge,keys=_prepare(roots,w)
    prepared=perf_counter()
    primary,evidence=_profile(bundle,edge)
    require(primary["totals"].get("unsupported_cells",0)==0,"unsupported live input domain")
    blob=wire(evidence)
    evidence_hash=_hash(blob)
    model_digest=_hash(wire(w))
    sealed=perf_counter()
    details,elapsed=_audit(bundle,edge,evidence,panel,seed,release,model_digest)
    require(details["F4_accepted"]==primary["totals"]["support"] and _hash(wire(evidence))==evidence_hash,
            "support mismatch")
    data=dict(panel=panel,seed=seed,archive_sha256=archive_hash,weight_sha256=model_digest,
              roots_sha256=roots_hash,geometry=primary,phase3e_prior=64**4-primary["totals"]["inputs"],
              evidence_sha256=evidence_hash,shadow_audit=details,edge_keys=keys,
              read_s=loaded-tic,prepare_s=prepared-loaded,search_and_seal_s=sealed-prepared,
              audit_s=elapsed,wall_s=perf_counter()-tic)
    mem=psutil.Process().memory_info()
    data.update(peak_bytes=getattr(mem,"peak_wset",mem.rss))
    if dest:
        path=Path(dest)
        with (path/f"{panel}-{seed}.json.gz").open("xb") as f:
            f.write(gzip.compress(blob,compresslevel=4,mtime=0))
        with (path/f"{panel}-{seed}.json").open("xb") as f:
            f.write(wire(data)+b"\n")
    return data


def summary(rows):
    total=Counter()
    audit=Counter()
    hist={}
    for row in rows:
        total.update(row["geometry"]["totals"])
        audit.update(row["shadow_audit"])
        for name,data in row["geometry"]["histograms"].items():
            hist.setdefault(name,Counter()).update(data)
    ratios=[Fraction(r["geometry"]["weakest"]["ratio"]) for r in rows if r["geometry"]["weakest"]]
    greedy=[Fraction(r["geometry"]["weakest_greedy"]) for r in rows if r["geometry"]["weakest_greedy"]]
    return dict(models=len(rows),totals=dict(total),histograms={k:dict(v) for k,v in hist.items()},
                minimum_universal_ratio=str(min(ratios)) if ratios else None,
                minimum_greedy_ratio=str(min(greedy)) if greedy else None,audit=dict(audit),
                models_non_nested=sum(d["geometry"]["totals"].get("non_nested",0)>0 for d in rows),
                prepare_s=sum(r["prepare_s"] for r in rows),search_s=sum(r["geometry"]["search_s"] for r in rows),
                audit_s=sum(r["audit_s"] for r in rows),wall_sum_s=sum(r["wall_s"] for r in rows),
                peak_bytes=max(r["peak_bytes"] for r in rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--all",action="store_true")
    parser.add_argument("--workers",type=int,choices=(1,2,3,4),default=1)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    release,config=verify_sources()
    roster=config["config"]["cohorts"]
    jobs=[(panel,seed,args.out) for panel in ("official","prospective") for seed in roster[panel]
          if args.all or seed in DEVELOPMENT]
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
    marker={f:_hash((HERE/f).read_bytes()) for f in SELF}
    tic=perf_counter()
    if args.workers==1:
        rows=[]
        for step,job in enumerate(jobs):
            d=run(job)
            rows.append(d)
            print(step+1,d["panel"],d["seed"],d["geometry"]["totals"].get("non_nested",0),
                  round(d["wall_s"],3),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows=[]
            for step,d in enumerate(pool.map(run,jobs,chunksize=1)):
                rows.append(d)
                print(step+1,d["panel"],d["seed"],d["geometry"]["totals"].get("non_nested",0),
                      round(d["wall_s"],3),flush=True)
    require(len(rows)==len(jobs) and {f:_hash((HERE/f).read_bytes()) for f in SELF}==marker,
            "incomplete run or source changed")
    subgroups=dict(development=[a for a in rows if a["panel"]=="official" and a["seed"] in DEVELOPMENT])
    if args.all:
        subgroups.update(official=[a for a in rows if a["panel"]=="official"],
                         other_official=[a for a in rows if a["panel"]=="official" and a["seed"] not in DEVELOPMENT],
                         prior_prospective=[a for a in rows if a["panel"]=="prospective"],all_archived=rows)
    report=dict(version="capacity-1",scope="Retrospective fixed Phase 3E geometry only; no new training or test cohort.",
                sources=marker,release_sha256=RELEASE,phase3d2_sha256=release["snapshot"],
                python=platform.python_version(),numpy=np.__version__,workers=args.workers,
                elapsed_s=perf_counter()-tic,cohorts={k:summary(v) for k,v in subgroups.items()})
    if args.out:
        with (args.out/"summary.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2,allow_nan=False)
    for panel,d in report["cohorts"].items():
        print(panel,d["models"],d["totals"].get("two",0),d["totals"].get("non_nested",0),
              d["audit"].get("signal_union_gain",0))


if __name__=="__main__":
    main()
