"""Seal reproducible secondary summaries and check the independently repeated five-token F0 IDs."""
import json
from collections import Counter,defaultdict
from statistics import mean,median
from hashlib import sha256
from .choice_replay import HERE,OUT,CHOICE,SCALE,CHOICE_SHA,SCALE_SHA,read,receipt,plan,save,require,wire
from .choice_stats import ALL,RULES,B,filekey,csv_file
from ...exhaustive.binding import verified_ids
from ...exhaustive import binding


def repeat_five():
    records=[]
    for item in plan():
        if item[0]!="5-64":continue
        w,seal,_,_=receipt(*item)
        result=json.loads(read(OUT/"counts"/(filekey(*item[:2])+".json")))["model"]
        ids=verified_ids(w,item[1])
        require(len(ids)==result["f0_failures"] and sha256(ids).hexdigest()==result["f0_digest"],
                "independent five-token failure mask changed")
        records.append(dict(seed=item[1],count=len(ids),raw=sha256(ids).hexdigest(),
                            source=item[-1],weights=seal["header"]["weights"]))
    require(len(records)==10,"missing five-token data")
    doc=dict(models=records,primary=binding.PRIMARY,
             repeat=sha256(read(binding.HERE/"reference_v1"/"complete.json")).hexdigest())
    save(OUT/"repeat_five.json",wire(doc))
    return doc


def summary(shape,records):
    group=[entry["model"] for entry in records]
    def total(attr):
        return sum(g.get(attr,0) for g in group)
    dom=total("inputs")
    require(len(group)==10 and len({g["weights"] for g in group})==10,"per shape models")
    k,v=map(int,shape.split("-"))
    require(dom==10*v**k,"shape count")
    f0=shape in ("4-64","5-64")
    a=total("exposed")
    roots=total("roots")
    data=dict(models=len(group),inputs=dom,ordered_roots=roots,rank_cells=total("rank_cells"),
              additional_empty_roots=10*v*(v+1)//2,eligible=a,eligible_inputs=total("exposed_mass"),
              eligible_all_tight=total("exposed_tight"),simultaneous=total("all_budgets_tight"),
              all_A=total("all_A"),zero_A=total("no_heterogeneous"),
              mixed_despite_all_A=total("mixed_despite_all_A"),nonchain=total("nonchain"),
              unresolved_A=total("C_fail_on_A"),chain_but_not_tight=total("chain_but_not_tight"),
              samples=total("sample_checks")//3,sample_candidate_checks=total("sample_checks"),
              sample_positive=total("sample_positive"),F0="full" if f0 else "sample_only",
              bytes_archive=total("archive_bytes"),peak_bytes=max(g["peak_bytes"] for g in group),
              timing={})
    if f0:
        data.update(failed=total("f0_failures"),strict=dom-total("f0_failures"),
                    false_accept=total("f0_false_accept"),failure_checks=total("independent_id_checks"))
    require(a+data["all_A"]+data["zero_A"]==roots,"exposure")
    require(data["simultaneous"]+data["nonchain"]+data["chain_but_not_tight"]==roots,"C2 status")
    for task in ("time_load_prepare","time_bounds","time_search","time_writing","time_generate",
                 "time_rebuild","time_read","time_dynamic","time_accounting","time_independent",
                 "time_total","time_compile_separate","audit_wall_s","process_s"):
        x=[g[task] for g in group]
        data["timing"][task]=dict(mean=mean(x),median=median(x),maximum=max(x))
    budgets={}
    for b in B:
        counts={k:total(k+"_"+b) for k in (*ALL,"fixed")}
        pp={k:100*x/dom for k,x in counts.items()}
        gain=counts["adaptive"]-counts["natural"]
        gap=counts["upper"]-counts["adaptive"]
        require(gain==total("gain_"+b) and gap==total("gap_"+b),"budget totals")
        if b=="0":require(not gain,"free reordering impossibility")
        row=dict(counts=counts,pct=pp,gain=gain,gain_pp=100*gain/dom,
                 gap=gap,gap_pp=100*gap/dom,exact_roots=total("exact_"+b),
                 exact_eligible=total("exposed_exact_"+b),
                 eligible_counts={k:total("exposed_"+k+"_"+b) for k in ALL},
                 improved_roots=total("positive_change_"+b),
                 peel_increment=total("P_add_"+b),natural_shift=total("shift_extra_"+b),
                 reaches_tenth_pp=1000*gain>=dom,models_reaching_tenth=total("achieved_tenth_"+b),
                 models_improved=sum(g["gain_"+b]>0 for g in group),
                 model_min_pp=min(g["gain_pp_"+b] for g in group),
                 model_max_pp=max(g["gain_pp_"+b] for g in group),
                 winners={name:total("winner_"+b+"_"+str(i)) for i,name in enumerate(RULES)})
        if f0:
            row["strict_unproved"]={k:data["strict"]-counts[k] for k in (*RULES,"adaptive","fixed")}
            require(min(row["strict_unproved"].values())>=0,"true ceiling violated")
        budgets[b]=row
    data["budgets"]=budgets
    split=defaultdict(Counter)
    top={}
    for r in records:
        for label,d in r["split"].items():split[label].update(d)
        for b,x in r["maximums"].items():
            if x["gap_"+b]>top.get(b,{}).get("gap_"+b,0):top[b]=x
    data["by_source"]=dict(split)
    data["largest"]=top
    data["full_loss_components"]=dict(early_insert=total("lost_from_placement"),
                 A_not_proved=total("lost_from_C_A"),recovered_by_other=total("recovered_after_C"))
    c=data["full_loss_components"]
    require(c["early_insert"]+c["A_not_proved"]-c["recovered_by_other"]==budgets["full"]["gap"],
            "loss decomposition")
    return data


def main():
    from argparse import ArgumentParser
    parser=ArgumentParser()
    parser.add_argument("--check-five",action="store_true")
    if parser.parse_args().check_five:
        print("matched",sum(r["count"] for r in repeat_five()["models"]))
        return
    register=plan()
    five=repeat_five()
    data=defaultdict(list)
    keys={}
    tables=[]
    gaps=[]
    for item in register:
        shape,seed,source=item
        key=filekey(shape,seed)
        files=[OUT/name/(key+".json") for name in ("counts","replay")]
        x,y=[json.loads(read(f)) for f in files]
        r=x["model"]
        status=json.loads(read(CHOICE/shape/str(seed)/"status.json"))
        require(y["dynamic"] and y["identical_search"] and y["content"]==r["payload"]
                and y["model"]==r["weights"] and y["audit"]==status["audit"]
                and (r["shape"],r["seed"])==(shape,seed),"two audits disagree")
        data[shape].append(x)
        tables.append(r)
        gaps+=x["gaps"]
        keys[key]=[sha256(read(f)).hexdigest() for f in files]
    result={s:summary(s,cases) for s,cases in data.items()}
    table=csv_file(tables)
    faults=csv_file(gaps)
    save(OUT/"models.csv",table)
    save(OUT/"root_gaps.csv",faults)
    discrepancy=OUT/"failures.jsonl"
    doc=dict(scope="CHOICE v1 secondary audit only",
             sources=dict(choice=CHOICE_SHA,scale=SCALE_SHA,q5_primary=five["primary"],q5_repeat=five["repeat"]),
             files={"models.csv":sha256(table).hexdigest(),"root_gaps.csv":sha256(faults).hexdigest()},
             receipts=keys,models=len(tables),gap_rows=len(gaps),arithmetic_dp=True,identical_proposals=True,
             secondary_incidents=[json.loads(s) for s in read(discrepancy).splitlines()] if discrepancy.exists() else [],
             by_shape=result)
    save(OUT/"summary.json",(json.dumps(doc,indent=2,allow_nan=False,sort_keys=True)+"\n").encode("ascii"))
    for s,d in result.items():
        z=d["budgets"]["full"]
        print(s,d["ordered_roots"],d["eligible"],z["gain_pp"],z["gap_pp"],z["models_reaching_tenth"])


if __name__=="__main__":main()
