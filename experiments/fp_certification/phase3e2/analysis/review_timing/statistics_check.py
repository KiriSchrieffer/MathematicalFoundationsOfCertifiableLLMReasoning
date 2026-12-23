"""Independent primary statistical checks on sealed wall clocks and exact group masses."""
from fractions import Fraction as F
from itertools import combinations
from functools import lru_cache
from statistics import median
from evidence import *


def number(d,k):return float(d[k])


def average(x):return math.fsum(x)/len(x)


def percentile(v,numerator):
    # Linear interpolation at alpha*(B-1), written without NumPy quantiles.
    a=sorted(v)
    low,rem=divmod((len(a)-1)*numerator,40)
    return a[low]+(a[min(low+1,len(a)-1)]-a[low])*(rem/40)


@lru_cache(None)
def draws(n):
    # Same prespecified PCG64 stream, reused for paired outcomes of the same length.
    indices=np.random.Generator(np.random.PCG64(202612222)).integers(0,n,10000*n)
    return indices.reshape((10000,n))


def summary(x):
    check(all(math.isfinite(a) for a in x),"invalid statistic")
    v=np.asarray(x,dtype=np.float64)
    n=len(x)
    indices=draws(n)
    ordered=np.sort(v[indices],axis=1)
    middle=((ordered[:,(n-1)//2]+ordered[:,n//2])/2).tolist()
    means=[math.fsum(row)/n for row in ordered.tolist()]
    return dict(n=n,least=min(x),most=max(x),mean=average(x),median=median(x),
                median_interval=[percentile(middle,1),percentile(middle,39)],
                mean_interval=[percentile(means,1),percentile(means,39)])


def exact_sign(n,w):
    # Symmetric Bernoulli tail from zero to the observed number of nonwins.
    a=total=1
    for i in range(1,n-w+1):
        a=a*(n-i+1)//i
        total+=a
    return F(total,1<<n)


def closed_holm(prob):
    # Holm is the consonant closure of Bonferroni intersection tests.
    labels=tuple(prob)
    def adjusted(t):
        return min(F(1),max(len(S)*min(prob[i] for i in S) for k in range(1,len(labels)+1)
                    for S in combinations(labels,k) if t in S))
    return {k:adjusted(k) for k in labels}


def primary(k4,k5,declared):
    config={
        "identical_signal_tree":([number(x,"optimized_total")/number(x,"reference_total") for x in k4],
                                   "median",.8,"below"),
        "versus_optimized_F0":([number(x,"ratio") for x in k4],"median",1.,"below"),
        "higher_coverage_5":([100*int(x["rank_gain"])/64**5 for x in k5],"mean",.1,"above")}
    prob={}
    result={}
    require_n=[96,96,32]
    for (key,(values,method,cut,direction)),n in zip(config.items(),require_n,strict=True):
        check(len(values)==n and all(math.isfinite(x) for x in values),"missing")
        lower=direction=="below"
        wins=sum(x<cut if lower else x>cut for x in values)
        if key=="higher_coverage_5":
            check(wins==sum(int(x["rank_gain"])*1000>64**5 for x in k5),"decimal cutoff")
        if key=="identical_signal_tree":
            check(wins==sum(5*F(number(x,"optimized_total"))<4*F(number(x,"reference_total")) for x in k4),
                  "exact legacy cutoff")
        prob[key]=exact_sign(n,wins)
        r=summary(values)
        a,b=r[method+"_interval"]
        passes=(b<cut if lower else a>cut)
        result[key]=dict(**r,eligible=n,cutoff=cut,primary=method,favorable=direction,
                         wins=wins,all_records=True,interval_satisfies=passes,sign_p=float(prob[key]))
    adj=closed_holm(prob)
    for name,data in result.items():
        data.update(holm=float(adj[name]),meets_rule=data["interval_satisfies"] and adj[name]<=F(1,20))
        for k,z in declared[name].items():
            independent=data[k]
            if type(z) is float:ok=close(z,independent)
            elif type(z) is list:ok=all(close(x,y) for x,y in zip(z,independent,strict=True))
            else:ok=(z==independent)
            check(ok,(name,k,z,independent))
        check(data["sign_p"]==declared[name]["sign_p"] and
              data["holm"]==declared[name]["holm"],"exact adjusted p")
        data.update(sign_exact=str(prob[name]),holm_exact=str(adj[name]),
                    ties_at_cut=sum(x==data["cutoff"] for x in config[name][0]))
    return result


def sensitivity(rows,pairs,old):
    n=len(rows)
    group=[]
    for r in rows:
        ps=[p for p in pairs if p["seed"]==r["seed"]]
        check(len(ps)==int(r["reps"]) and all(i==int(p["repetition"]) for i,p in enumerate(ps)),
              "missing paired repeats")
        by=[float(p["proof"])/float(p["scan"]) for p in ps]
        cold=[(float(p["proof"])+float(p["build_proof"]))/(float(p["scan"])+float(p["build_scan"])) for p in ps]
        check(median(by)==float(r["ratio"]) and median(cold)==float(r["cold_ratio"]),"pair-first reduction")
        group.append(ps)
    def column(key):return [number(x,key) for x in rows]
    def met(key):return summary(column(key))
    result=dict(n=n,repeats=len(pairs),first_order={},ratios={},components={})
    fields=("ratio","cold_ratio","proof","scan","proof_cpu","scan_cpu","proof_total",
            "proof_candidate","proof_checking","proof_materialize","proof_load_prepare",
            "proof_search_generate","proof_archive","proof_clear_rebuild","proof_reload","proof_replay",
            "scan_prepare","scan_scan","scan_compact","build_proof","build_scan",
            "proof_bytes","raw_bytes","id_bytes","batch_peak","untimed_window","before_sparse")
    for label in fields:
        rec=met(label)
        key="timed_"+label
        if key in old["estimates"]:
            compare=old["estimates"][key]
            for k in ("mean","median","most","least"):check(close(compare[k],rec[k]),("profile",key,k))
            for k in ("mean_interval","median_interval"):
                check(all(close(p,q) for p,q in zip(compare[k],rec[k],strict=True)),("interval",key,k))
        result["ratios" if label in ("ratio","cold_ratio") else "components"][label]=rec
    for first in ("scan","proof"):
        selected=[float(r["ratio"]) for r in rows if r["first"]==first]
        result["first_order"][first]=dict(models=len(selected),
            median=median(selected) if selected else None,mean=average(selected) if selected else None)
    raw_p=[float(x["proof"]) for x in pairs]
    raw_s=[float(x["scan"]) for x in pairs]
    cp,cs=float(rows[0]["build_proof"]),float(rows[0]["build_scan"])
    result.update(warm_wins=sum(p<s for p,s in zip(raw_p,raw_s,strict=True)),
                  cold_wins=sum(p+cp<s+cs for p,s in zip(raw_p,raw_s,strict=True)),
                  warm_model_wins=sum(r<1 for r in column("ratio")),
                  cold_model_wins=sum(r<1 for r in column("cold_ratio")),
                  max_pair=max(p/s for p,s in zip(raw_p,raw_s,strict=True)),
                  gross_wall_ratio=math.fsum(raw_p)/math.fsum(raw_s),
                  pooled_first_compile_per_shape=(math.fsum(raw_p)+cp)/(math.fsum(raw_s)+cs),
                  median_reciprocal=median(1/r for r in column("ratio")),
                  inverse_median=1/median(column("ratio")),
                  median_of_stage_sum_discrepancy=max(abs(float(r["proof_total"])-
                     float(r["proof_without_ids"])-float(r["proof_materialize"])) for r in rows),
                  proof_external_overhead=median(float(x["proof"])-float(x["proof_total"]) for x in pairs),
                  scan_external_overhead=median(float(x["scan"])-float(x["scan_prepare"])-
                             float(x["scan_scan"])-float(x["scan_compact"]) for x in pairs),
                  max_cpu_wall_proof=max(float(x["proof_cpu"])/float(x["proof"]) for x in pairs),
                  max_cpu_wall_scan=max(float(x["scan_cpu"])/float(x["scan"]) for x in pairs),
                  strict=sum(int(x["proved"]) for x in rows),wrong=sum(int(x["refuted"]) for x in rows),
                  ties=sum(int(x["ties"]) for x in rows),domain=sum(int(x["inputs"]) for x in rows),
                  artifact_bytes=sum(int(x["proof_bytes"]) for x in rows))
    if len(group[0])>1:
        result["alternation_sensitivity"]=summary([
              median(number(w,"ratio") for w in tests if w["first"]=="proof")-
              median(number(w,"ratio") for w in tests if w["first"]=="scan") for tests in group])
        result["ratio_median_vs_medians"]=summary([number(r,"ratio")-
                number(r,"proof")/number(r,"scan") for r in rows])
        result["replicate_max_min_ratio"]=summary([max(number(w,"ratio") for w in a)/
                min(number(w,"ratio") for w in a) for a in group])
        result["legacy"]={k:met(k) for k in ("identical_ratio","excluded_compile","legacy_bytes",
                  "reference_total","optimized_total","reference_compile_included","optimized_compile_included",
                  "reference_setup","optimized_setup","reference_search","optimized_search",
                  "reference_verify","optimized_verify","reference_checking","optimized_checking")}
        for order in ("reference","optimized"):
            ratios=[number(r,"identical_ratio") for r in rows
                    if (r["original_order"].index("reference")<r["original_order"].index("optimized"))
                    ==(order=="reference")]
            result["legacy"][order+"_first"]=dict(n=len(ratios),median=median(ratios))
    return result


def main():
    pin()
    key=load(HERE/"bindings.json")
    rows=table(HERE/"models.csv",key["model_rows"])
    pairs=table(HERE/"pairs.csv",key["pair_rows"])
    ref=load(DATA/"report"/"summary.json",SUMMARY)
    k4=[r for r in rows if r["shape"]=="4-64"]
    k5=[r for r in rows if r["shape"]=="5-64"]
    tests=primary(k4,k5,ref["tests"])
    by={shape:sensitivity(batch,[r for r in pairs if r["shape"]==shape],ref["cohorts"][shape])
        for shape,batch in (("4-64",k4),("5-64",k5))}
    p0=math.fsum(number(x,"proof") for x in pairs)
    s0=math.fsum(number(x,"scan") for x in pairs)
    total=dict(proof_pair_walls=p0,scan_pair_walls=s0,
               proof_compile=number(rows[0],"build_proof"),scan_compile=number(rows[0],"build_scan"),
               other_window_seconds=math.fsum(number(x,"untimed_window") for x in rows),
               model_slots=(timestamp(key["last"])-timestamp(key["first"])).total_seconds())
    report=dict(scope="sealed main timing only, no supplemental data",bindings=sha(read(HERE/"bindings.json")),
                tests=tests,by_shape=by,total_accounting=total)
    save(HERE/"summary.json",(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("ascii"))
    for k,test in tests.items():
        primary_key=test["primary"]
        print(k,test[primary_key],test[primary_key+"_interval"],test["wins"],test["holm"],test["meets_rule"])


if __name__=="__main__":main()
