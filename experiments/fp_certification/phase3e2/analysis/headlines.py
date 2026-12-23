"""Standard-library reconciliation of the public-facing counts. Does not load any model."""
from pathlib import Path
from csv import DictReader
from json import loads
from fractions import Fraction
from collections import Counter
from statistics import median
from math import isclose
import sys

BASE=Path(__file__).resolve().parents[1]
MAIN="results/confirm_v1/report/"


def table(p):
    with (BASE/p).open(encoding="utf-8-sig",newline="") as f:return list(DictReader(f))


def read(p):return loads((BASE/p).read_bytes())


def exact(flag,description):
    if not flag:raise ValueError(description)


def outcomes():
    def by_id(p):
        rows=table(p)
        mapping={(r["cohort"],r["seed"],r["input_id"]):r for r in rows}
        exact(len(mapping)==len(rows)==517,"duplicate or missing member")
        return mapping
    old=by_id("../phase3e/report/missed_inputs.csv")
    db=by_id("diagnostics/results/misses.csv")
    done=by_id("results/historical_v2/recovery.csv")
    exact(old.keys()==db.keys()==done.keys(),"different historical members")
    kind=Counter()
    for k,v in old.items():
        row=done[k]
        loss=bool(int(v["contains_failure"]))
        exact(Fraction(row["margin"])==Fraction(db[k]["margin"])==Fraction(v["exact_margin"])>0,
              "different scalar margin")
        exact(row["cause"]==db[k]["cause"] and loss==row["cause"].startswith("mixed_"),"cause changed")
        exact(int(row["recovered"])==1 and int(row["new_size"])>0,"not recovered")
        kind["mixed" if loss else "pure"]+=1
        kind["single" if int(row["new_size"])==1 else "multiple"]+=1
    exact(kind=={"mixed":485,"pure":32,"single":40,"multiple":477},"ownership")
    print("517 matched",dict(kind),"absolute headroom (pp)",format(100*len(old)/(183*64**4),".11f"))
    main=read(MAIN+"summary.json")
    exact(main["measured"]==main["eligible"]==208 and not main["missing"] and main["include_timing"],"panel")
    tests=main["tests"]
    exact(len(tests)==3 and all(t["meets_rule"] for t in tests.values()),"frozen primary rules")
    restored=0
    sample=0
    above=0
    improved=0
    for label,n in [("4-64",96),("5-64",32),("10-64",32),("20-64",32),("10-128",16)]:
        rows=table(MAIN+label+".csv")
        exact(len(rows)==n==len({a["weights"] for a in rows}),"duplicate model")
        k,v=map(int,label.split("-"))
        total=v**k
        gains=[]
        for r in rows:
            gain=int(r["adaptive_full"])-int(r["natural_full"])
            exact(int(r["domain"])==total and gain==int(r["choice_gain"])>=0 and
                  int(r["adaptive_full"])<=int(r["upper_full"])<=total,"rank accounting")
            above+=int(1000*gain>=total)
            improved+=int(gain>0)
            gains.append(gain)
            if k<6:
                p=int(r["strict"])
                exact(p==int(r["verified_strict"]) and p+int(r["target_ties"])+int(r["wrong"])==total,
                      "verification totals")
                restored+=total-p
                sample+=total
        delta=100*sum(gains)/(total*n)
        print(label,n,"adaptive minus natural (pp)",round(delta,7))
        if label=="5-64":
            exact(isclose(delta,tests["higher_coverage_5"]["mean"],abs_tol=1e-12),"coverage")
        if k<6:
            ratio=median(float(r["timed_ratio"]) for r in rows)
            print("  warm proof/scan",round(ratio,7))
        if k==4:
            point=median(float(r["optimized_time_total"])/float(r["reference_time_total"]) for r in rows)
            exact(isclose(point,tests["identical_signal_tree"]["median"]) and
                  isclose(ratio,tests["versus_optimized_F0"]["median"]),"paired timing")
            print("  reduction at identical proof (%)",round((1-point)*100,5))
    exact((restored,sample,above,improved)==(31371789,35970351104,168,208),"main counts")
    f=read("analysis/review_numeric/panel.json")["summary"]["forecast"]
    prec=read("analysis/review_numeric/precision.json")["counts"]
    exact(f["actual_both"]+f["actual_neither"]==f["total"]==2468480 and
          f["contradictions"]==0 and prec["large_raw_gap"]==829031,"original F4")
    late=table("residue/test/groups.csv")
    exact(sum(r["all_strict"]=="True" for r in late)==393 and len(late)==1718,"fixed peak")
    for width,expected in ((24,(3,1073)),(31,(4,1117))):
        groups=[r for r in late if r["before"]=="False" and int(r["free"])>=2 and int(r["minimum_linked"])<=width]
        exact((len(groups),sum(int(r["mass"]) for r in groups))==expected and
            len({r["seed"] for r in groups})==expected[0] and
            all(r["all_strict"]=="True" and int(r["minimum_old"])<=width and
                    int(r["directions"])==1 and int(r["partial_symbols"])<int(r["mass"]) for r in groups),
            "independence at tested budget")
        print("  R5 vs aggregate31 at",width,"columns",*expected)
    exact(sum(int(r["pay_old"]) for r in late if r["memoryless"]=="True")==1403 and
          sum(int(r["pay_linked"]) for r in late if r["memoryless"]=="True")==1367,"projection cost")
    raw=read("analysis/suffix_audit.json")["totals"]
    exact(raw["suffixes"]==sum(int(r["suffixes"]) for r in late) and raw["novel"]==4,"second optimizer")
    allrows=table("analysis/cohorts.csv")
    exact(len(allrows)==len({r["canonical"] for r in allrows})==448,"model ledger")
    exact(sum(int(r["reference_domain"] or 0) for r in allrows)==158376919040,"scope")
    print("model ledger",len(allrows),"directly referenced",sum(r["full_reference"]=="True" for r in allrows))


if __name__=="__main__":outcomes()
