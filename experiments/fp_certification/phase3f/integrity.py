"""Portable checks for the Phase 3F design dossier. Python 3.11+, stdlib only.

The manifest is an inventory of post-hoc planning work, not a preregistration.
Use --review for consistency only. --seal is create-only and never updates a file.
"""
import argparse
import csv
from collections import defaultdict,Counter
from fractions import Fraction
from hashlib import sha256
import gzip
import json
from math import comb
from pathlib import Path
import re


BASE=Path(__file__).resolve().parent
OUT=BASE/"results"
MANIFEST=BASE/"MANIFEST.json"
OLD="7295c1bd68f53028e0400899a5339b4dc6ce527c50af2facba353de150aad224"
SIZES={"4-64":96,"5-64":32,"10-64":32,"20-64":32,"10-128":16}


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def document(relative):
    path=OUT/relative
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)


def table(name):
    with (OUT/name/"models.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    result={int(row["seed"]):row for row in rows}
    require(len(rows)==len(result),"duplicate seed: "+name)
    return result


def check_design():
    spec=json.loads((BASE/"experiment-design.json").read_bytes())
    require(spec["status"]=="planning_only" and
            all(spec[k] is False for k in ["training_started","frozen","enrollment_created"]),"draft")
    for name in spec["source_documents"]:require((BASE/name).is_file(),name)
    M=spec["sample"]["candidate_pool"]
    n=spec["sample"]["sample_size"]
    alpha=Fraction(spec["test"]["alpha"])
    r=M*9//10
    k=spec["test"]["critical_success_count"]
    require((M,n,r,k,alpha)==(4096,320,3686,297,Fraction(1,20)) and
            r==spec["test"]["null_max_success_count"],"draft hypothesis")
    require(spec["event"]["D"]==64**5 and spec["sample"]["reference_pairs"]==64**5*n and
            spec["sample"]["shape"]==[5,64,32] and spec["stress"]["n"]==32 and
            not spec["stress"]["use_for_primary"],"draft population")
    require(spec["secondary_exact_recovery"]["primary_values_unchanged"] and
            not spec["secondary_exact_recovery"]["separate_inference"],"outcomes")
    # Sum by failures instead of successes. Evaluate with exact rational arithmetic.
    def p(t,K=r):
        return Fraction(sum(comb(M-K,i)*comb(K,n-i) for i in range(n-t+1)),comb(M,n))
    power=document("power.json")["selected"]
    require(power["sample"]==n and power["at_least"]==k and p(k)<=alpha<p(k-1),"critical value")
    require(all(power[tag]==float(v) for tag,v in [("size",p(k)),("previous",p(k-1)),
               ("power_3840",p(k,3840)),("power_3892",p(k,3892))]),"power disagreement")
    return spec


def check_rows():
    a,b,truth,abl,access,exact=[table(name) for name in
             ("bracket","all_budgets","short_audit","ablation","attainable","optimal")]
    short={s for s,r in a.items() if r["shape"] in ("4-64","5-64")}
    require(Counter(r["shape"] for r in a.values())==SIZES and a.keys()==b.keys(),"model list")
    require(len(short)==128 and short==truth.keys()==abl.keys()==access.keys()==exact.keys(),"short list")
    gaps=document("all_budgets/summary.json")["groups"]
    good=Counter()
    stats=Counter()
    for seed,r in a.items():
        shape=r["shape"]
        k,v=map(int,shape.split("-"))
        D=v**k
        row=b[seed]
        require(row["weights"]==r["weights"] and int(r["domain"])==D==int(row["domain"]),"identity")
        raw=(OUT/"bracket"/"models"/f"{seed}.json").read_bytes()
        require({k:str(t) for k,t in json.loads(raw).items()}==r,"model csv")
        profile=document(f"profiles/{seed}.gz")
        require(profile["sha"]==digest(raw) and len(profile["roots"])==int(r["roots"])-int(r["roots_yes"]),
                "residual membership")
        stats["roots"]+=int(r["roots"])
        stats["nontrivial"]+=len(profile["roots"])
        lo=hi=0
        for budget in ("0","1","2","full"):
            L,U,V=[int(r[k+"_"+budget]) for k in ("primal","inner_upper","outer_upper")]
            require(lo<=L<=U<=V<=D and hi<=V and V-L<=int(row["same_budget"])<=int(row["epsilon"]),"rank bounds")
            if seed in short:require(U<=int(truth[seed]["true_upper_"+budget])<=V,"reference")
            lo,hi=L,V
        good[shape]+=int(10000*int(row["epsilon"])<=D)
        if seed not in short:continue
        t=truth[seed]
        u=abl[seed]
        z=exact[seed]
        require(z["weights"]==r["weights"]==t["weights"]==access[seed]["weights"],"short identity")
        require(digest(gzip.decompress((OUT/f"bracket/short/{seed}.gz").read_bytes()))==r["outer_mask"],"masks")
        T=D-int(t["nonpositive"])
        require(T==int(t["strict"])==int(z["strict"]) and L==int(z["delivered"]) and V==int(u["plus_pair"])
                and L<=V<=int(u["only_pure"])<=D,"short volumes")
        require(T-L==int(z["missing"])==sum(int(z[j]) for j in ("individual","joint","numerical","solver"))
                and int(z["individual"])==int(access[seed]["individual"]),"four-term identity")
        require(int(z["inner_optimum"])==L+int(z["solver"]) and
                int(z["semantic_optimum"])==int(z["inner_optimum"])+int(z["numerical"])==T-int(z["syntax"]) and
                V==int(z["semantic_optimum"])+int(z["outer_relaxation"])+int(z["position_relaxation"]),"exact caps")
        require(V-L==int(u["after_gap"]) and int(z["max_total"])<=int(z["max_signed"])<=
                int(z["max_original"])==int(row["epsilon"]),"all budgets")
        stats["labels"]+=D
        stats["nonpositive"]+=D-T
        stats["ties"]+=int(t["ties"])
        stats["short_roots"]+=int(r["roots"])
        stats["open_short"]+=len(profile["roots"])
    require(stats=={"roots":3399248,"nontrivial":40266,"short_roots":606816,"open_short":256,
                    "labels":35970351104,"nonpositive":31371789,"ties":6},"provenance")
    require(good=={name:t["within_one_hundredth"] for name,t in gaps.items()}==
            {"4-64":92,"5-64":30,"10-64":28,"20-64":19,"10-128":13},"threshold tally")
    for shape,expect in [("4-64",(1225898,275,133,214)),("5-64",(104601762,16445,3918,5489))]:
        rows=[r for r in exact.values() if r["shape"]==shape]
        require(tuple(sum(int(u[t]) for u in rows) for t in ("individual","joint","numerical","solver"))==
                expect,"reported decomposition")
    print("models",len(a),"short",len(short),"root data",dict(stats))
    return exact


def check_proofs(spec,exact):
    def index(name):
        rows=document(name)
        data={tuple(r[k] for k in ("seed","q","m","n")):r for r in rows}
        require(len(rows)==len(data)==256,name)
        return data
    upper=index("supports/signs.gz")
    refs=index("optimal/roots.gz")
    proofs=index("refinement/proofs.gz")
    small=document("refinement/point_minimum.gz")
    require(upper.keys()==proofs.keys()==refs.keys()=={tuple(r["key"]) for r in small},"root match")
    truth=Counter()
    counts=Counter()
    bills=defaultdict(Counter)
    for k,p in proofs.items():
        seed,q,m,n=k
        g=upper[k]
        r=refs[k]
        w=p["work"]
        require(p["weights"]==exact[seed]["weights"] and p["signed_trace"]==g["trace"] and
                p["optimum"]==r["truth"]["values"] and len(p["witnesses"])==m,"closure")
        require(set(g["outer"])<=set(p["final_upper_edges"])<=set(r["edges"])<=
                set(p["final_lower_edges"])<=set(g["inner"]),"support intervals")
        for b,(order,z) in enumerate(p["witnesses"]):
            require(sorted(order)==list(range(m)) and len(z)==m and set(z)<={0,1} and
                    sum(x!=y for x,y in zip(z,z[1:]))<=b,"charged structure")
            require(sum(((i+1)**n-i**n)*x for i,x in enumerate(z))==p["optimum"][b],"word value")
            active=0
            for j,f in zip(order,z,strict=True):
                active|=1<<j
                if f:require(not any(h&(1<<j) and active&h==h for h in p["final_lower_edges"]),"blocked position")
            truth["orders"]+=1
        for name in ("initially_open","exact_points","unstable_types","remaining_types"):
            counts[name]+=w[name]
        truth["scanned"]+=sum(g["labels"])
        require(w["exact_points"]==sum(len(t) for _,t in p["history"]),"point accounting")
        u=bills[seed]
        u["summed_quotient_states_per_model"]+=w["max_states"]*(1+w["families_evaluated"])
        u["quotient_states_per_call"]=max(u["quotient_states_per_call"],w["max_states"])
        u["residual_inputs_per_model"]+=sum(g["labels"])
        u["distinct_scalar_queries_per_model"]+=w["exact_points"]
    require(counts==dict(initially_open=815,exact_points=189,unstable_types=209,remaining_types=21)
            and truth==dict(orders=3757,scanned=6103480),"post-hoc counts")
    require(sum(r["points"] for r in small)==188 and sum(len(r["necessary"]) for r in small)==187,
            "point minimum")
    limits=spec["secondary_exact_recovery"]["limits"]
    require(all(bills[s][k]<=limit for s in bills for k,limit in limits.items()),"pilot work estimate")
    print("replay tallies",dict(counts),dict(truth))


def check_docs():
    total=0
    for path in BASE.glob("*.md"):
        s=path.read_text(encoding="utf8")
        require(s.count("$$")%2==0 and "\ufffd" not in s,"math or Unicode: "+str(path))
        for label in re.findall(r"\]\(([^)]+)\)",s):
            if label.startswith(("http:","https:","#")):continue
            file=label.split("#")[0]
            ref=(path.parent/file).resolve()
            require(ref.is_relative_to(BASE.parent) and ref.exists(),f"{path.name} -> {label}")
            total+=1
    for f in BASE.rglob("*.py"):compile(f.read_bytes(),str(f),"exec")
    old=BASE.parent/"phase3e2"/"INVENTORY.json"
    require(digest(old.read_bytes())==OLD,"prior inventory")
    print("verified local links",total)


def inventory():
    items={}
    for p in sorted(BASE.rglob("*")):
        if not p.is_file() or p==MANIFEST or p.suffix in {".pyc",".pyo"} or any(
                t in p.parts for t in ("__pycache__",".pytest_cache")):continue
        require(p.resolve().is_relative_to(BASE),"external file")
        raw=p.read_bytes()
        items[p.relative_to(BASE).as_posix()]=[len(raw),digest(raw)]
    return dict(stage="Phase 3F planning",registered=False,algorithm="SHA256",
                previous_inventory=OLD,files=len(items),bytes=sum(v[0] for v in items.values()),objects=items)


def run():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--review",action="store_true",help="check data, skip the file inventory")
    modes.add_argument("--seal",action="store_true",help="create a new post-hoc manifest if none exists")
    modes.add_argument("--check",action="store_true",help="compare with the archived inventory (default)")
    args=parser.parse_args()
    check_docs()
    check_proofs(check_design(),check_rows())
    if args.review:return
    current=inventory()
    if args.seal:
        with MANIFEST.open("xb") as f:
            f.write(json.dumps(current,sort_keys=True,indent=1,ensure_ascii=True).encode("ascii")+b"\n")
    prior=json.loads(MANIFEST.read_bytes())
    if prior!=current:
        a,b=prior["objects"],current["objects"]
        changes=[k for k in set(a)|set(b) if a.get(k)!=b.get(k)]
        raise ValueError(("inventory difference",len(changes),sorted(changes)[:8]))
    print("inventory",prior["files"],prior["bytes"],digest(MANIFEST.read_bytes()))


if __name__=="__main__":run()
