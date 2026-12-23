"""Normalize archived diagnostic evidence. All statistics are post hoc."""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
from io import StringIO
import gzip
from itertools import product
import json
from math import prod
from pathlib import Path
import sqlite3
from .frozen import HERE, MISSED, ANCHOR, cases, sha, wire, identifier, decode, sample
from .ferrers import Matrix, forest_curve, optimum
from ...phase3c.checker import require

ROOT=HERE/"results"
LOGICAL="3639924c94e5528e39bfb4e69d53397a7844dd4d06a34d225affa826fa96f2e5"


def load():
    payload=gzip.decompress((ROOT/"diagnosis.json.gz").read_bytes())
    require(sha(payload)==LOGICAL,"diagnostic archive drift")
    doc=json.loads(payload)
    require(doc["release"]==ANCHOR and doc["missed"]==MISSED,"source drift")
    return doc["models"]


def packed(row):
    return {k:(int(v) if isinstance(v,bool) else
               json.dumps(v,separators=(",",":")) if isinstance(v,(list,tuple,dict)) else v)
            for k,v in row.items()}


def csv_data(items):
    stream=StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(items[0]))
    writer.writeheader()
    writer.writerows(items)
    return stream.getvalue().encode("utf-8-sig")


def case_row(r,g):
    state=g["path"][-1]
    q=r["point"]
    x=r["x"]
    n=r["nearest_failure"]
    reason=("mixed_depth_cap" if n else
            ("pure_singleton_envelope" if g["count"]==1 else "pure_multi_envelope"))
    scalar=("F4" if not q["unresolved_f4"] else
            "H" if q["old_ok"] else
            "P0" if all(b["pass_at_zero"] for b in r["prefix"]["curves"].values()) else
            "P31" if r["prefix"]["policy_pass"] else "unresolved")
    trace=next(y for y in r["signed_errors"] if y["rival"]==r["rival"])
    sign=lambda t: "+" if t[0]>0 else "-" if t[1]<0 else "?"
    extra={}
    for k in ("F4","H","P0","P31"):
        support=r["min_cuts_rule"][k]
        extra[k+"_isolation_depth"]=len(support) if support is not None else None
        extra[k+"_isolation_axes"]=support
        extra[k+"_continued_depth"],extra[k+"_continued_size"]=r["continued"].get(k,[None,None])
    return packed(dict(cohort=r["cohort"],seed=r["seed"],input_id=r["input_id"],
        t0=x[0],t1=x[1],t2=x[2],t3=x[3],target=r["target"],rival=r["rival"],
        margin=r["margin"],low=r["low"],real_lower_1e12=r["real_interval_1e_minus_12"][0],
        real_upper_1e12=r["real_interval_1e_minus_12"][1],real_sign=sign(r["real_interval_1e_minus_12"]),
        group_key=r["cell"],root_record=r["root"],terminal_record=r["terminal_record"],
        depth=r["depth"],terminal_size=g["count"],cause=reason,middle_accepted=r["middle_accepted"],
        middle_terminal=r["alternate_middle_terminal"],ancestor_indices=[s["index"] for s in g["path"]],
        group_axes=g["axes"],first_max_position=state["first_max"],max_score=state["max_score"],
        gate_triggered=state["half_trigger"],gate_ticks44=state["gate_ticks44"],
        F4_group_ticks44=state["f4_ticks44"],F4_group_rival=state["f4_rival"],
        F4_group_blocker=state["f4_minimizer"],group_failed_rivals=state["unresolved_f4"],
        group_H_failed_rivals=state["unresolved_half"] if state["half_trigger"] else None,
        group_H_ticks40=min([p["weighted"] for p in (state["half"] or [])],default=None),
        blocker_id=n["id"] if n else None,blocker_tokens=n["x"] if n else None,
        blocker_competitor=n["rival"] if n else None,blocker_margin=n["margin"] if n else None,
        blocker_diff_axes=n["different_axes"] if n else None,
        pure_depth=len(r["min_cuts_truth"]),pure_hits=r["min_cuts_truth"],
        largest_pure_size=r["largest_truth_rectangle"],floor80_sep=r["F3_floor80"],
        floor80_joint=r["F4_floor80"],floor80_D_exact=r["D_exact_floor80"],
        point_F4_ticks44=q["f4_ticks44"],point_H_ticks40=min(
            [p["weighted"] for p in (q["half"] or [])],default=None),
        D=r["D"],point_F4_rival=q["f4_rival"],point_first_success=scalar,
        point_min_prefix=(r["prefix"] or {}).get("common_earliest"),
        point_y_varying=(r["prefix"] or {}).get("y_nonconstant"),
        point_dominant_rounding=trace["largest_signed_magnitude"],**extra))


def group_row(model,g):
    sc=g["path"][-1]
    p=g["exact"]
    require(sc["index"]==g["terminal"] and sc["size"]==g["count"],"branch")
    return packed(dict(group_key=g["key"],cohort=model["cohort"],seed=model["seed"],
        terminal_record=g["terminal"],count=g["count"],depth=sc["depth"],axes=g["axes"],
        positives=g["positives"],failures=g["failures"],mixed=bool(g["failures"]),
        n_positive=len(g["positives"]),n_false=len(g["failures"]),
        varying_axes=sum(len(a)>1 for a in g["axes"]),gate_ticks44=sc["gate_ticks44"],
        F4_ticks44=sc["f4_ticks44"],gate_triggered=sc["half_trigger"],
        F4_arg=sc["f4_minimizer"],F4_rival=sc["f4_rival"],
        F4_arg_bad=sc["f4_minimizer"] in g["failures"],D_exact_floor80=p["exact_D_floor80"],
        F3_floor80=p["f3_floor80"],F4_floor80=p["f4_floor80"],
        F3_signal_arg=p["f3_signal_arg"],F3_loss_arg=p["f3_loss_arg"],
        F4_exact_worst=p["f4_arg"],F4_signal_floor80=p["f4_signal_floor80"],
        F4_loss_floor80=p["f4_loss_floor80"],F4_exact_rival=p["f4_j"],
        H_failed=sc["unresolved_half"] if sc["half_trigger"] else None,
        first_group_prefix=(g["prefix"] or {}).get("common_earliest")))


def shape(g):
    dims=[i for i,a in enumerate(g["axes"]) if len(a)>1]
    require(len(dims)<=2,"not a two-axis box")
    idx=dims+[None]*(2-len(dims))
    by_axis=[g["axes"][i] if i is not None else [None] for i in idx]
    ids=[]
    for a in by_axis[0]:
        row=[]
        for b in by_axis[1]:
            x=[v[0] for v in g["axes"]]
            for i,t in zip(idx,(a,b),strict=True):
                if i is not None:
                    x[i]=t
            row.append(identifier(x))
        ids.append(row)
    require(sorted(i for row in ids for i in row)==sorted(g["positives"]+g["failures"]),"axes")
    return ids


def profile(g,rule):
    members={r["id"]:r for r in g["member_evidence"]}
    def label(i):
        if rule=="truth":
            return int(i in g["positives"])
        if rule=="H_singleton":
            return int(members[i]["old"])
        if rule=="F4":
            return int(members[i]["F4_ticks44"]>=16)
        raise ValueError(rule)
    ids=shape(g)
    table=[[label(i) for i in row] for row in ids]
    f=Matrix(table)
    plans=f.plans()
    total=sum(map(sum,table))
    budget=min(p.cost() for p in plans if p.value==total)
    opt=[optimum(plans,b) for b in range(budget+1)]
    curves=[p.value for p in opt]
    for p in opt:
        hits=[]
        for accept,rows,cols in f.leaves(p):
            if accept:
                for i,j in product(rows,cols):
                    require(table[i][j],"false active rectangle")
                    hits.append(ids[i][j])
        require(len(hits)==len(set(hits))==p.value, "incorrect selected mass")
    return dict(key=g["key"],rule=rule,n=f.n,m=f.m,corners=f.turns,row_order=f.row_order,
        column_order=f.col_order,degree=f.degree,ordered_ids=ids,at_most_cuts=curves,
        row_splits=opt[-1].rows,col_splits=opt[-1].cols,
        witnesses=[dict(corners=p.corners,rows=p.rows,cols=p.cols,value=p.value) for p in opt])


def tables(models):
    cases_sorted=[]
    groups=[]
    members=[]
    errors=[]
    for model in models:
        table={g["key"]:g for g in model["groups"]}
        for g in table.values():
            groups.append(group_row(model,g))
            for member in g["member_evidence"]:
                row=dict(cohort=model["cohort"],seed=model["seed"],group_key=g["key"])
                members.append(packed({**row,**member}))
        for r in model["inputs"]:
            cases_sorted.append(case_row(r,table[r["cell"]]))
            for e in r["signed_errors"]:
                row=dict(cohort=r["cohort"],seed=r["seed"],input_id=r["input_id"],
                         group_key=r["cell"],true_rival=r["rival"],rival=e["rival"],
                         center=e["center"],denominator=e["denominator_relative_to_exact_h_sum"],
                         largest=e["largest_signed_magnitude"])
                values={**row,**e["signed"]}
                values["sum_exact"]=str(F(row["center"])+sum(F(x) for x in e["signed"].values()))
                if row["true_rival"]==row["rival"]:
                    require(F(values["sum_exact"])==F(r["margin"]),"error telescope changed")
                errors.append(packed(values))
    key=lambda row:(row["cohort"],row["seed"],row["input_id"])
    cases_sorted.sort(key=key)
    require(list(map(key,cases_sorted))==sorted(map(key,cases())),"case ordering")
    return dict(groups=groups,misses=cases_sorted,members=members,signed_errors=errors)


def sql_write(filename,tables):
    if filename.exists():
        raise FileExistsError(filename)
    db=sqlite3.connect(filename)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        for table,rows in tables.items():
            def sqlite_type(k):
                present={type(r[k]) for r in rows if r[k] is not None}
                if present=={int} and all(r[k] is None or abs(r[k])<1<<63 for r in rows):
                    return "INTEGER"
                return "TEXT"
            types={k:sqlite_type(k) for k in rows[0]}
            schema=[f'"{k}" {t}' for k,t in types.items()]
            primary=dict(groups="group_key",misses="cohort,seed,input_id",
                         members="cohort,seed,id",signed_errors="cohort,seed,input_id,rival")
            schema.append("PRIMARY KEY("+primary[table]+")")
            if table!="groups":
                schema.append("FOREIGN KEY(group_key) REFERENCES groups(group_key)")
            db.execute(f'CREATE TABLE "{table}" ('+','.join(schema)+')')
            tuples=[tuple(str(r[k]) if t=="TEXT" and r[k] is not None else r[k]
                          for k,t in types.items()) for r in rows]
            db.executemany(f'INSERT INTO "{table}" VALUES ('+','.join('?' for _ in types)+')',tuples)
        db.execute("CREATE INDEX by_terminal ON misses(group_key)")
        db.execute("CREATE INDEX by_reason ON misses(cause,point_first_success)")
        db.execute('''CREATE VIEW counterexample AS SELECT a.cohort,a.seed,a.input_id,a.group_key,
                      b.id AS counterexample_id,b.rival AS counterexample_rival,b.margin AS counterexample_gap
                      FROM misses a JOIN members b ON a.group_key=b.group_key AND a.blocker_id=b.id''')
        require(not db.execute("PRAGMA foreign_key_check").fetchall(),"dangling foreign key")
        require(db.execute("PRAGMA integrity_check").fetchone()[0]=="ok","database")
        db.commit()
    finally:
        db.close()


def histogram(values):
    return {str(k):v for k,v in sorted(Counter(values).items(),key=lambda kv:str(kv[0]))}


def summarize(rows,groups):
    return dict(inputs=len(rows),models=len(set((r["cohort"],r["seed"]) for r in rows)),
        groups=len(groups),mixed_groups=sum(bool(g["failures"]) for g in groups),
        low=sum(r["low"] for r in rows),depth=histogram(r["depth"] for r in rows),
        nearest_failure=histogram(r["nearest_failure"] is not None for r in rows),
        real_positive=sum(r["real_interval_1e_minus_12"][0]>0 for r in rows),
        real_negative=[(r["seed"],r["input_id"]) for r in rows if r["real_interval_1e_minus_12"][1]<0],
        middle=sum(r["middle_accepted"] for r in rows),
        gate_cases=sum(1 for g in groups if g["path"][-1]["half_trigger"]),
        projected_arg_bad=sum(g["path"][-1]["f4_minimizer"] in g["failures"] for g in groups),
        min_depth=histogram(len(r["min_cuts_truth"]) for r in rows),
        numerics=dict(point_F3=sum(r["F3_exact_sign"]>0 for r in rows),
                      point_F4=sum(r["F4_exact_sign"]>0 for r in rows),
                      point_exact_D=sum(r["D_exact_sign"]>0 for r in rows),
                      single_H=sum(r["point"]["old_ok"] for r in rows),
                      prefix=histogram(r["prefix"]["common_earliest"] for r in rows if r["prefix"])),
        methods={name:dict(isolation_depth=histogram(None if r["min_cuts_rule"][name] is None else
                                  len(r["min_cuts_rule"][name]) for r in rows),
                           extra_signal_depth=histogram(r["continued"].get(name,[None])[0] for r in rows),
                           first_multi=sum(r["continued"].get(name,[None,0])[1]>1 for r in rows),
                           first_low=sum(r["low"] and name in r["continued"] for r in rows))
                 for name in ("F4","H","P0","P31")})


def collect():
    models=load()
    tables_out=tables(models)
    inputs=[r for m in models for r in m["inputs"]]
    groups=[g for m in models for g in m["groups"]]
    summary=dict(scope="post hoc diagnostic domain, not a coverage claim",release=ANCHOR,source=MISSED,
                 logical=LOGICAL,total=summarize(inputs,groups),
                 cases_in_groups=len(tables_out["members"]),groups_with_two_axes=sum(
                     g["varying_axes"]==2 for g in tables_out["groups"]),
                 groups_by_reason=histogram(r["cause"] for r in tables_out["misses"]),
                 point_first_success=histogram(r["point_first_success"] for r in tables_out["misses"]),
                 first_rounding=histogram(r["point_dominant_rounding"] for r in tables_out["misses"]))
    for mixed,tag in [(True,"mixed"),(False,"pure")]:
        summary[tag]=summarize([r for r in inputs if bool(r["nearest_failure"])==mixed],
                               [g for g in groups if bool(g["failures"])==mixed])
    peer=HERE.parent/"capacity"/"results"/"postcheck.json"
    if peer.exists():
        doc=json.loads(peer.read_bytes())
        claimed={(m["panel"],m["seed"],i) for m in doc["models"] for r in m["rectangles"] for i in r["positive_members"]}
        proved={(r["cohort"],r["seed"],r["input_id"]) for r in inputs if r["F4_exact_sign"]>0}
        require(claimed==proved, "independent rectangle evidence disagrees")
        summary["peer_match"]={"sha256":sha(peer.read_bytes()),"equal_F4_ids":len(claimed)}
    geometry={}
    for name in ("truth","F4","H_singleton"):
        plans=[profile(g,name) for g in groups]
        geometry[name]=plans
        summary[name+"_budget"]=dict(curve=forest_curve([p["at_most_cuts"] for p in plans]),
                   corner_histogram=histogram(len(p["corners"]) for p in plans),
                   cost_histogram=histogram(len(p["at_most_cuts"])-1 for p in plans))
    summary["source_hashes"]={n:sha((HERE/n).read_bytes()) for n in
          ("prefix.py","frozen.py","diagnose.py","ferrers.py","report.py")}
    return tables_out,geometry,summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT)
    args=parser.parse_args()
    data,geometry,summary=collect()
    files={f"{k}.csv":csv_data(items) for k,items in data.items()}
    files["geometry.json"]=wire(geometry)
    files["summary.json"]=(json.dumps(summary,indent=2,allow_nan=False)+"\n").encode()
    if args.write:
        args.out.mkdir(exist_ok=True,parents=True)
        sql_write(args.out/"failures.sqlite3",data)
        for name,contents in files.items():
            with (args.out/name).open("xb") as f:
                f.write(contents)
    for name,contents in files.items():
        require((args.out/name).read_bytes()==contents,"archive differs: "+name)
    db=sqlite3.connect((args.out/"failures.sqlite3").as_uri()+"?mode=ro",uri=True)
    try:
        for table,rows in data.items():
            columns=list(rows[0])
            stored=db.execute(f'SELECT * FROM "{table}" ORDER BY rowid').fetchall()
            normalize=lambda row:tuple(None if v is None else str(v) for v in row)
            require([normalize(s) for s in stored]==[normalize([r[c] for c in columns]) for r in rows],"SQL mismatch")
        require(db.execute("SELECT count(*) FROM counterexample").fetchone()[0]==485,"counterexample view")
    finally:
        db.close()
    print("recovered",summary["groups_by_reason"],summary["point_first_success"])
    print("full budgets",[(n,len(summary[n+"_budget"]["curve"])-1,summary[n+"_budget"]["curve"][-1])
                          for n in geometry])


if __name__=="__main__":
    main()
