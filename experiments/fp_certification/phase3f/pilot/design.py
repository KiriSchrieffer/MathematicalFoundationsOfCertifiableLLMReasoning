"""Recompute the decision quantities and the proposed finite-population power curve.

Not a registration. There is no seed drawing, no training and no test-set update.
"""
import csv,json,io,sys
from fractions import Fraction
from math import comb
from statistics import median
from .base import need,OUT,BUDGETS,SHAPES,wire,archive,oldfile,PANEL


def population_tail(M,N,K,c):
    return Fraction(sum(comb(K,x)*comb(M-K,N-x)
              for x in range(max(c,0,N+K-M),min(K,N)+1)),comb(M,N))


def register_power():
    M,N=4096,192
    r0=M*9//10
    cut=next(x for x in range(170,N+1) if population_tail(M,N,r0,x)<=Fraction(1,20))
    need(population_tail(M,N,r0,cut-1)>Fraction(1,20),"cut")
    return dict(planned_population=M,planned_n=N,largest_null=r0,needed=cut,
          p_below=float(population_tail(M,N,r0,cut-1)),
          type1=float(population_tail(M,N,r0,cut)),
          power=[dict(successes=k,probability=float(population_tail(M,N,k,cut)))
                       for k in [3840,3892,3974]])


def cases(name):
    with (OUT/name/"models.csv").open(encoding="utf8") as f:
        return {int(row["seed"]):row for row in csv.DictReader(f)}


def cross():
    sources=cases("bracket")
    truth=cases("short_audit")
    vectors=cases("all_budgets")
    schedule=json.loads((OUT/"all_budgets"/"uniform.json").read_bytes())
    uniform={r["seed"]:r["uniform_gaps"] for r in schedule}
    need(len(sources)==208 and set(sources)==set(vectors)==set(uniform) and len(truth)==128,"panels")
    result={}
    for shape,n in SHAPES:
        k,v=map(int,shape.split("-"))
        dom=v**k
        prior=list(csv.DictReader(io.StringIO(oldfile(PANEL/"report"/(shape+".csv")).decode("utf-8-sig"))))
        need(len(prior)==n,"shape")
        losses=[]
        rest=[]
        confirmed=[]
        gaps=[]
        eps=[]
        agree=0
        flag=0
        totals=[0]*3
        exposed=[0]*4
        events=[]
        for model in prior:
            seed=int(model["seed"])
            r=sources[seed]
            vector=vectors[seed]
            need(r["weights"]==model["weights"]==vector["weights"] and r["shape"]==vector["shape"]==shape,"identity")
            caps=uniform[seed]
            need(len(caps)==v-1 and min(caps)>=0 and max(caps)==int(vector["same_budget"]),"all budgets")
            E=int(vector["epsilon"])
            need(max(caps)<=E<=dom,"bound")
            for tag,b in zip(BUDGETS,(0,1,2,-1)):
                lower=int(r["primal_"+tag])
                need(lower==int(model["adaptive_"+tag]) and
                      int(r["outer_upper_"+tag])-lower==caps[b] and
                      int(r["inner_upper_"+tag])<=int(model["upper_"+tag]),"prior run")
            agree+=int(E==0)
            flag+=int(E*10000<=dom)
            eps.append(E)
            gaps.append(caps[-1])
            for i,label in enumerate(("primal_full","inner_upper_full","outer_upper_full")):totals[i]+=int(r[label])
            for i,label in enumerate(("exposed","exposed_yes","exposed_no","exposed_open")):exposed[i]+=int(r[label])
            if k>5:continue
            a=truth[seed]
            need(a["weights"]==r["weights"] and int(a["strict"])==int(model["strict"]) and
                 int(a["nonpositive"])==int(model["failed"]) and int(a["ties"])==int(model["target_ties"]),"F0")
            missing=int(a["strict"])-int(r["primal_full"])
            forced=max(0,int(a["strict"])-int(r["outer_upper_full"]))
            need(missing==int(a["misses"]) and forced==int(a["min_geometry_by_reverse"]) and
                 forced<=int(a["min_geometry_by_reference"])<=int(a["max_geometry_by_reference"])<=missing,
                 "loss decomposition")
            losses.append(missing)
            rest.append(forced)
            if missing>0:confirmed.append(Fraction(forced,missing))
            events.append(E*10000<=dom and missing>0 and forced*20>=missing*19)
        def pp(a):return float(Fraction(100*a,dom))
        profile=dict(n=n,full_pct=[float(Fraction(100*a,n*dom)) for a in totals],
                 mean_full_gap_pp=float(Fraction(sum(gaps)*100,n*dom)),
                 mean_max_gap_pp=float(Fraction(sum(eps)*100,n*dom)),max_gap_pp=pp(max(eps)),
                 number_exact=agree,within_001pp=flag,exposed=exposed)
        if k<=5:
            profile.update(pooled_missing=sum(losses),pooled_forced=sum(rest),
                pooled_share=float(Fraction(sum(rest),sum(losses))),eligible=len(confirmed),
                model_mean_share=float(sum(confirmed)/len(confirmed)),model_min_share=float(min(confirmed)),
                model_median_share=float(median(confirmed)),joint_pass=sum(events))
        result[shape]=profile
    return result


if __name__=="__main__":
    doc=dict(reanalysis=cross(),proposal=register_power())
    archive(OUT/"design.json",wire(doc),"--save" in sys.argv)
    print(doc["proposal"])
    for a,item in doc["reanalysis"].items():print(a,item["mean_max_gap_pp"],item["within_001pp"])
