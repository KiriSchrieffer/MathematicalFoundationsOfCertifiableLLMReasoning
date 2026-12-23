"""Join three independently checked layers without invoking benchmark/timing drivers."""
import argparse
import csv
from io import StringIO
from math import isclose,comb
from statistics import median
from collections import Counter
from source import *
from layout import BASE,CHOICES,METHODS,PRICES
from position import DP_SHA

ARMS=(*CHOICES,"mechanism")
TITLES=("natural_joint_vs_natural_coarse_joint","natural_joint_vs_natural_separate",
        "mechanism_joint_vs_mechanism_separate","mechanism_joint_vs_natural_joint",
        *(f"adaptive_{b}_vs_natural_{b}" for b in PRICES))


def ref_tables():
    root=OLD/"before_timing"
    csvs={}
    for shape,n in DOMAIN.items():
        rows=list(csv.DictReader(StringIO(read(root/(shape+".csv")).decode("utf-8-sig"))))
        require(len(rows)==n and all(r["shape"]==shape for r in rows),"table scope")
        for r in rows:
            key=shape+"-"+r["seed"]
            require(key not in csvs,"duplicate")
            csvs[key]=r
    summary=json.loads(read(root/"summary.json"))
    require(not summary["include_timing"],"wrong summary")
    return csvs,summary


def join(item,old):
    tag=name(item)
    matched=[]
    bindings={}
    for role in ("arithmetic","rank","orders","directions","bounded"):
        raw=read(HERE/role/(tag+".json"))
        rec=json.loads(raw)
        require(rec.get("model",rec.get("id"))==tag and rec.get("weights",rec.get("weight"))==old["weights"],
                "cross-check "+role)
        bindings[role]=digest(raw)
        matched.append(rec)
    s,a,c,proof,moves=matched
    e=Evidence(item)
    require(proof["verified"] and proof["seal"]==item["audit"] and
            proof["rows"]==e.v and proof["data"]==e.order["content"],"dynamic replay")
    require(a["job"]==c["job"]==item["audit"] and e.identity==a["weights"],"archive")
    require(s["sample_digest"]==e.audit["ranks"]["samples"] and
            s["total"]==sum(a["sample"].get(x,0) for x in ("uniform","stress0","stress1")),"sample linkage")
    require(s["counts"]["uniform_positive"]==int(old["uniform_strict"]) and
            s["counts"]["uniform"]==int(old["uniform_n"])==256,"sample label")
    data=dict(shape=e.shape,seed=e.seed,domain=e.domain,weights=e.identity,job=item["audit"])
    data["DP_verified_queries"]=proof["rows"]
    for b,d in moves["by_cut"].items():
        require(d.get("tight",0)==c["dominance"][b]["tight_informative"] and
                d.get("omits",0)==c["dominance"][b]["upper_and_omits_informative"],
                "bounded exposure")
        for key,count in d.items():data["finite_"+b+"_"+key]=count
    if data.get("finite_1_unknown",0):
        file=read(HERE/"isolated"/(tag+".json"))
        bindings["isolated"]=digest(file)
        isolated=json.loads(file)
        require(isolated["weight"]==e.identity and len(isolated["roots"])==data["finite_1_unknown"],
                "late-symbol test")
        data["finite_1_from_raw"]=sum(r["universal_at_one"] for r in isolated["roots"])
        data["finite_1_high_witnesses"]=sum(len(r["blocked"]) for r in isolated["roots"])
    for key,v in c["counts"].items():
        if key in old:require(int(old[key])==v,"counter "+key)
        data[key]=v
    require(data["inputs"]==int(old["domain"]),"domain")
    for key,num in c["checks"].items():data["checked_"+key]=num
    for b in PRICES:
        for k,val in c["dominance"][b].items():data["b"+b+"_"+k]=val
        net=data["adaptive_"+b]-data["natural_"+b]
        require(net==data.get("b"+b+"_added_N",0)-data.get("b"+b+"_lost_N",0),"net change")
        data["retained_"+b]=data["natural_"+b]+data.get("b"+b+"_retained_gain_N",0)
        require(data["natural_"+b]<=data["retained_"+b]<=data["adaptive_"+b],"retention")
    for mode in BASE:
        scheme=a["scale"][mode]
        for k,z in scheme["census"].items():
            key=mode+"_"+k
            if key in old:require(int(old[key])==z,"adaptive rank field "+key)
            data[key]=z
        data[mode+"_budget_points"]=scheme["global_points"]
        for k in ("fine_atoms","fine_groups","multi_groups","multi_atoms"):
            data[mode+"_"+k]=scheme["changes"].get(k,0)
        require(data[mode+"_fine_groups"]==int(old[mode+"_flip_groups"]),"rank flip groups")
        data[mode+"_tightened_declaration"]=e.rank[mode]["lower_bound_profile"]["ranks_tighter"]
        require(int(old[mode+"_tightened"])==data[mode+"_tightened_declaration"],"declared profile")
    for key,val in a["sample"].items():data["tested_"+key]=val
    for key,val in s["counts"].items():data["scalar_"+key]=val
    data["scalar_total"]=s["total"]
    require(data["natural_joint"]==data["natural_full"] and
            data["natural_coarse_joint"]==data["natural_0"]==data["adaptive_0"] and
            not data.get("bfull_upper_and_omits",0),"full rank guarantee")
    for key,raw,ref in (("scale",e.rank,"scale"),("order",e.order,"order")):
        for stage,z in raw["times"].items():
            field=ref+"_"+stage+"_s"
            require(isclose(float(old[field]),float(z),abs_tol=1e-12),"time copy "+field)
            data[field]=z
    data["scale_bytes"]=e.rank["bytes"]["compressed"]
    data["order_bytes"]=e.order["bytes_archive"]
    data["rank_elapsed_declaration_s"]=e.seal["rank"]["elapsed"]
    data["process_peak_bytes"]=e.audit["peak_bytes"]
    require(int(old["scale_bytes"])==data["scale_bytes"] and int(old["order_bytes"])==data["order_bytes"]
            and isclose(float(old["process_mib"])*2**20,data["process_peak_bytes"]),"cost metadata")
    data["choice_gain"]=data["adaptive_full"]-data["natural_full"]
    data["choice_gap"]=data["upper_full"]-data["adaptive_full"]
    for k,key in (("choice_gain","choice_pp"),("choice_gap","choice_upper_pp")):
        require(data[k]==int(old[k]) and isclose(float(old[key]),100*data[k]/e.domain,abs_tol=1e-12),
                "measured gain")
    if a["truth"] is not None:
        t=a["truth"]
        require(t["failed"]==c["checks"]["members"] and not t["wrong_accept"] and
                t["strict"]==int(old["strict"])==int(old["verified_strict"]),"strict aggregate")
        for key in ("wrong","strict","failed","ties"):
            require(t[key]==int(old["target_ties" if key=="ties" else key]),"F0 numeric")
            data[key]=t[key]
        data["failure_ids"]=t["digest"]
        for arm in METHODS:
            require(t["accepted"][arm]==data[arm+"_full" if arm!="mechanism" else arm+"_joint"],
                    "F0 rank overlap")
            for key in ("mixed","pure"):
                label=key+"_"+arm
                data[label]=t[key][arm]
                require(data[label]==int(old[label]),"terminal "+label)
    return data,dict(general=c["examples"],finite=moves["examples"]),bindings


def ratio_comparison(rows,r):
    raw={}
    for field in TITLES:
        left,right=field.split("_vs_")
        net=[x[left]-x[right] for x in rows]
        pp=[100*t/x["domain"] for t,x in zip(net,rows,strict=True)]
        n10=sum(1000*t>=x["domain"] for t,x in zip(net,rows,strict=True))
        comparison=dict(net=sum(net),mean_pp=sum(pp)/len(pp),median_pp=median(pp),min_pp=min(pp),
                        max_pp=max(pp),wins=sum(t>0 for t in net),losses=sum(t<0 for t in net),
                        ties=sum(t==0 for t in net),at_least_point1=n10)
        test=r["difference"][field]
        require(all(comparison[k]==test[k] for k in ("net","wins","losses","ties","at_least_point1")),
                "cross comparison "+field)
        for k,v in (("mean_pp","mean"),("median_pp","median"),("min_pp","least"),("max_pp","most")):
            require(isclose(comparison[k],test["pp"][v],abs_tol=1e-13),"comparison rate "+field)
        raw[field]=comparison
    return raw


def summarize(rows,old):
    total=lambda key:sum(x.get(key,0) for x in rows)
    area=total("domain")
    require(len(rows)==old["n"],"size")
    for field,value in old["counts"].items():
        if all(field in x for x in rows) and type(value) is int:
            require(total(field)==value,"shape totals "+field)
    out=dict(models=len(rows),domain=area,shape=rows[0]["shape"],
             difference=ratio_comparison(rows,old),coverage={},budgets={},costs={},samples={},profiles={})
    for key in ("roots","rank_cells","exposed","exposed_tight","all_budgets_tight",
                "no_heterogeneous","checked_informative","checked_informative_tight",
                "checked_informative_mass","checked_mixed_all_A","checked_placement_not_chain",
                "checked_chain_but_incomplete","checked_n1_exposed"):
        out["profiles"][key]=total(key)
    for m in BASE:
        out[m]={k:total(m+"_"+k) for k in ("coarse_cells","fine_cells","signal","separate","joint",
             "coarse_joint","coarse_separate","joint_gain","prefix","interior_gain","cost1","cost2",
             "full_cost","budget_points","fine_groups","multi_groups","multi_atoms","tightened_declaration")}
    for b in PRICES:
        observed={method:total(method+"_"+b) for method in (*CHOICES,"adaptive","upper","retained")}
        observed["mechanism"]=total("b"+b+"_mechanism_mass")+total("empty_accepted")
        exact=total("exact_"+b)
        prefix="b"+b+"_"
        fields=("contains","upper_and_contains","upper_and_omits","upper_and_omits_informative",
                "preserves_N","lost_N","added_N","retained_gain_N","gain_M","tight_exposed",
                "tight_informative","gap_placement","gap_chain_incomplete","gap_full_A","improves")
        d={k:total(prefix+k) for k in fields}
        d["upper_hits"]=exact
        d["upper_and_omits_models"]=sum(x.get(prefix+"upper_and_omits",0)>0 for x in rows)
        d["models_losing_natural"]=sum(x.get(prefix+"lost_N",0)>0 for x in rows)
        d["models_gaining_mechanism"]=sum(x.get(prefix+"gain_M",0)>0 for x in rows)
        for k in ("omits_","upper_omits_","info_upper_omits_"):
            d[k[:-1]]={m:total(prefix+k+m) for m in ARMS}
        d["informative_mass"]={m:total(prefix+m+"_informative") for m in (*CHOICES,"adaptive","upper")}
        d["counts"]=observed
        if b in ("1","2"):
            d["bounded_equality"]={k:total("finite_"+b+"_"+k) for k in
                 ("eligible","tight","omits","omits_NCP","omits_N","guaranteed","excluded","unknown",
                  "unknown_and_omits","from_raw","high_witnesses")}
            classes=d["bounded_equality"]
            classes["universal"]=classes["guaranteed"]+classes["from_raw"]
            classes["nonuniversal"]=classes["tight"]-classes["universal"]
            require(classes["nonuniversal"]>=classes["omits"],"classification contradiction")
        d["gap_pp"]=100*(observed["upper"]-observed["adaptive"])/area
        d["winner_roots"]={m:total("winner_"+b+"_"+str(i)) for i,m in enumerate(CHOICES)}
        require(d["upper_and_contains"]+d["upper_and_omits"]==exact and
                d["added_N"]-d["lost_N"]==observed["adaptive"]-observed["natural"],"comparison accounting")
        out["budgets"][b]=d
    require(out["budgets"]["full"]["counts"]["mechanism"]==out["mechanism"]["joint"],"mechanism full")
    for field in ("natural_coarse_joint","natural_separate","natural_joint","mechanism_joint",
                  "chain_full","peel_full","adaptive_full","upper_full","retained_full"):
        out["coverage"][field]=total(field)*100/area
    for key in ("scale_total_s","scale_compile_separate_s","order_total_s","order_compile_separate_s",
                "order_dynamic_s","order_search_s","rank_elapsed_declaration_s","process_peak_bytes",
                "scale_bytes","order_bytes"):
        values=[x[key] for x in rows]
        out["costs"][key]=dict(mean=mean0(values),median=median(values),max=max(values))
    for label in ("uniform","stress0","stress1"):
        out["samples"][label]=dict(n=total("scalar_"+label),strict=total("scalar_"+label+"_positive"),
                tie=total("scalar_"+label+"_tie"),
                certified={m:total("tested_"+label+"_"+m) for m in METHODS})
    if "failed" in rows[0]:
        out["truth"]=dict(strict=total("strict"),failed=total("failed"),wrong=total("wrong"),
                          target_ties=total("ties"),false_accepted=0,
                          mixed={m:total("mixed_"+m) for m in METHODS},pure={m:total("pure_"+m) for m in METHODS})
    return out


def mean0(seq):return sum(seq)/len(seq)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    check_cpu(args.cpu)
    refs,old=ref_tables()
    cases={}
    identities=set()
    examples={}
    allrows=[]
    hashes={}
    for item in jobs():
        tag=name(item)
        r,notes,h=join(item,refs.pop(tag))
        require(r["weights"] not in identities,"duplicate model")
        identities.add(r["weights"])
        allrows.append(r)
        hashes[tag]=h
        if any(notes.values()):examples[tag]=notes
    require(not refs,"unmatched references")
    for shape in DOMAIN:
        group=[r for r in allrows if r["shape"]==shape]
        cases[shape]=summarize(group,old["cohorts"][shape])
        a=cases[shape]
        print(shape,len(group),a["difference"]["adaptive_full_vs_natural_full"]["mean_pp"],
              [a["budgets"][z]["upper_and_omits"] for z in PRICES],a["budgets"]["full"]["lost_N"])
    if args.check:return
    cols=list(dict.fromkeys(key for row in allrows for key in row))
    buffer=StringIO(newline="")
    wr=csv.DictWriter(buffer,fieldnames=cols)
    wr.writeheader()
    for r in allrows:
        for k in cols:
            if k not in r and k.startswith(("b0_","b1_","b2_","bfull_","checked_","scalar_","tested_","finite_")):r[k]=0
        wr.writerow(r)
    table=buffer.getvalue().encode("utf-8-sig")
    output(HERE/"models.csv",table)
    output(HERE/"counterexamples.json",wire(examples))
    incident={z.name:[json.loads(x) for x in z.read_bytes().splitlines()] for z in HERE.glob("failures_*.jsonl")}
    before=OLD/"before_timing"
    files={n:digest(read(before/n)) for n in ["summary.json",*[s+".csv" for s in DOMAIN]]}
    record=dict(models=len(allrows),scope="confirm_v1 rank recheck, pre-timing only",measurement=SOURCE,
                cases=cases,rows=digest(table),witnesses=digest(wire(examples)),before=files,
                secondary=hashes,incidents=incident,position_dp=DP_SHA)
    output(HERE/"summary.json",(json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("ascii"))


if __name__=="__main__":main()
