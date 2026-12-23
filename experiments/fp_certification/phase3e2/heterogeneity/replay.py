"""Independent scalar scoring, file digests and a full historical API round trip."""
from itertools import combinations
import csv,json,math
from time import perf_counter
from pathlib import Path
from .archive import HERE,RESULTS,rows,sha,wire,require,save_csv
from .extract import weights
from .model import predict,evaluate,TARGETS,parameters,COMPARATORS
from .fit import historical
from ..pipeline import signature


def locked():
    require(sha((HERE/"freeze.json").read_bytes())==
            "73160cd7a69c849fe7758e3e808bce40ba01ea2cba9421cd572ee4a09ddf6a72",
            "local lock drift")
    lock=json.loads((HERE/"freeze.json").read_bytes())
    for k,v in lock["sha256"].items():
        require(sha((HERE/k).read_bytes())==v,"changed file "+k)


def alternative_score(summary,x):
    terms=[coef*math.copysign(math.log1p(abs(x[k])),x[k])
           for k,coef in summary["coefficients"].items()]
    s=math.fsum([summary["intercept"],*terms])
    return max(0,min(64**4,math.expm1(s)))


def sign_exact(w,l):
    # Accumulation by recurrence with Python integers.
    n=w+l
    c=s=1
    for i in range(1,l+1):
        c=c*(n+1-i)//i
        s+=c
    return s/2**n


def independent(records,result):
    prm=parameters()
    p={}
    for t in TARGETS:
        metrics=result["targets"][t]
        z=[]
        for r in records:
            s=r["prediction"]
            support=s["support"]
            require(support["proxy_primary_opportunity"]==
                    support["proxy_primary_middle"]-support["proxy_primary_signal"],"split identity")
            require(support["residual_gap"]==support["proxy_primary_signal"]+support["proxy_row_micro"],
                    "residual estimator")
            require(support["numeric_gap"]==max(0,support["proxy_row_narrow"]-support["proxy_row_micro"]),
                    "numerical estimator")
            x=dict(failed=64**4-r["strict"],low=r["low"],residual=64**4-r["prior"],**support)
            y={"split":r["signal_H"]-r["middle_H"],"H":r["signal_H"]-r["signal_F4"],
               "frontier":r["frontier"]-r["signal_H"],"headroom":r["strict"]-r["signal_H"]}[t]
            truth=math.copysign(math.log1p(abs(y)),y)
            estimates={m:alternative_score(table,x) for m,table in prm["fit"][t].items()}
            estimates["zero"]=0.
            require(math.isclose(estimates["structural"],s["estimates"][t],abs_tol=1e-12),
                    "uncalibrated estimate")
            z.append({k:(math.log1p(v)-truth)**2 for k,v in estimates.items()})
        probs=[]
        for base in list(COMPARATORS)+["zero"]:
            diff=[d[base]-d["structural"] for d in z]
            wins=sum(u>0 for u in diff)
            losses=sum(u<0 for u in diff)
            d=metrics["paired"][base]
            require((wins,losses)==(d["wins"],d["losses"]),"paired wins")
            require(math.isclose(math.fsum(diff)/len(records),d["mean_reduction"],abs_tol=1.e-12),
                    "paired loss")
            require(sign_exact(wins,losses)==d["p_sign"],"sign test mismatch")
            if base!="zero":probs.append(d["p_sign"])
        if t!="headroom":
            p[t]=max(probs)
            require(p[t]==metrics["intersection_p"],"IUT mismatch")
    # Holm as the closure of Bonferroni intersection tests.
    for t in p:
        maximum=max(len(s)*min(p[k] for k in s)
                    for count in range(1,len(p)+1) for s in combinations(p,count) if t in s)
        require(min(maximum,1.)==result["targets"][t]["holm_p"],"closed testing mismatch")


def run():
    locked()
    reboot=perf_counter()
    values,inputs=[],[]
    for k,(r,h) in enumerate(zip(rows(),historical(),strict=True)):
        w=weights(r)
        p=json.loads(wire(predict(w)))
        require(p["weights"]==signature(w)==h["weights"],"canonical signature")
        for name,val in p["support"].items():
            if name in h["x"]:require(val==h["x"][name],"wire feature mismatch")
        counts={key:int(r[key]) for key in ("signal_H","signal_F4","middle_H","strict","prior","low")}
        inputs.append(dict(prediction=p,weight_sha256=p["weights"],
                           frontier=counts["signal_H"]+h["y"]["frontier"],**counts))
        values.append(dict(cohort=r["cohort"],seed=r["seed"],weight=p["weights"],
                           digest=sha(wire(p)),**p["estimates"]))
        if k%20==0:print(k,round(perf_counter()-reboot,2),flush=True)
    result=evaluate(inputs)
    independent(inputs,result)
    locked()
    print(save_csv(RESULTS/"historical_api_check.csv",values))


if __name__=="__main__":run()
