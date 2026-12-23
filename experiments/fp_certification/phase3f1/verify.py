"""Fast local cross-check of 3F.1 results. Only the standard library is required."""
from collections import Counter
from math import isqrt
import ast,argparse,json,re
from .base import ROOT,E,F,ANCHORS,OUT,records,index,sha,need,wire

SEAL=ROOT/"INVENTORY.json"


def read(name):return json.loads((OUT/f"{name}.json").read_bytes())


def documents():
    tally=Counter()
    for p in ROOT.glob("*.md"):
        s=p.read_text("utf8")
        need("\ufffd" not in s and "\x00" not in s,p.name)
        lines=s.splitlines()
        fence=False
        width=0
        local=0
        for j,line in enumerate(lines,1):
            if line.lstrip().startswith("```"):
                fence=not fence
                continue
            if fence:continue
            local+=line.count("$$")
            if line.startswith("|"):
                if width:need(line.count("|")==width,(p.name,j,"table"))
                width=line.count("|")
            else:width=0
            for href in re.findall(r"\]\(([^)]+)\)",line):
                if href.startswith("https://"):
                    tally["web_links"]+=1
                    continue
                path=(p.parent/href.split("#")[0]).resolve()
                need(path.is_relative_to(ROOT.parent) and path.exists(),(p.name,j,href))
                tally["local_links"]+=1
        need(local%2==0 and not fence,p.name+" math or code")
        tally["reports"]+=1
    for p in ROOT.glob("*.py"):
        tree=ast.parse(p.read_bytes())
        for t in ast.walk(tree):
            if isinstance(t,ast.ImportFrom):
                need(t.level<=1 and not (t.module or "").startswith("experiments."),p.name+" imported old implementation")
            if isinstance(t,ast.Import):
                need(not any(x.name.startswith("experiments.") for x in t.names),"legacy import")
        tally["python_modules"]+=1
    for p in ROOT.glob("*.cpp"):
        need('#include "' not in p.read_text("utf8"),p.name+" includes local sources")
        tally["cpp_modules"]+=1
    return dict(tally)


def counters():
    f=read("finite")["summary"]
    total=sum(1<<sum(1 for h in range(1,1<<m) if h.bit_count()<=n)
             for m in range(1,6) for n in range(1,(2 if m==5 else 5)+1))
    need(total==f["complete_hypergraphs"]==116262 and f["saturation_only_contradictions"]==2040,"scope")
    need(read("upgrade")["summary"]["sparse_families"]==82481,"T2+")
    g=read("geometry")
    need(g["least_m_by_s"]==[4*s-isqrt(3*s*s+1) for s in range(1,81)],"T3+")
    need(sum(m//2 for m in range(2,161))==g["summary"]["parameters"]==6400,"grid")
    need(len(read("boundaries")["cases"]["continuous_rounding_fails"])==7,"integer threshold")
    need(read("stress")["quantifiers"]["all_orders"]==[0,1,3],"changed order")
    n=sum(4**p for p in (1,2,4,6,8,8,9))
    need(read("information")["summary"]["labelled_worlds"]==n==read("measure")["summary"]["world_checks"],
         "labelled completions")
    t=read("templates")["summary"]
    for key,v in [("models",lambda m,s:1),("words",lambda m,s:m*m),("rivals",lambda m,s:m**3),
                  ("incorrect",lambda m,s:s),("one_cut_rank_preferred",lambda m,s:m>4*s),
                  ("one_cut_axis_preferred",lambda m,s:m<4*s),("one_cut_ties",lambda m,s:m==4*s)]:
        need(sum(v(m,s) for m in range(2,63) for s in range(1,m//2+1))==t[key],key)
    need(max(read("constants")["maximum_actual_parameters"].values())<=8,"range")


def cohorts():
    b=read("bridge")
    c=read("curves")["summary"]
    p=read("panel")
    old={int(x["seed"]):x for x in records("bracket/models.csv")}
    uni={x["seed"]:x["uniform_gaps"] for x in records("all_budgets/uniform.json")}
    aliases={int(x["seed"]):x for x in records("all_budgets/models.csv")}
    need(len(old)==len(b["models"])==len(p["models"])==208,"cohort")
    total=Counter()
    facts=Counter()
    same=0
    for r,z in zip(p["models"],b["models"],strict=True):
        s=r["seed"]
        x=old.pop(s)
        k,v=map(int,x["shape"].split("-"))
        need(s==z["seed"] and r["shape"]==x["shape"]==z["shape"],s)
        need(r["order_sha"]==x["order"] and r["negative_sha"]==x["outer_mask"],"mask digest")
        total.update(r["stats"])
        facts.update(z["facts"])
        a,y=z["lower"],z["upper"]
        need(0<=a[0] and y[-1]<=v**k and len(a)==len(y)==v-1 and a==sorted(a) and y==sorted(y),"monotonicity")
        gaps=[hi-lo for lo,hi in zip(a,y,strict=True)]
        need(min(gaps)>=0 and gaps==uni[s] and z["arbitrary_budget_gap"]==int(aliases[s]["epsilon"]),"all b")
        need(max(gaps)<=z["arbitrary_budget_gap"],"envelope")
        same+=int(max(gaps)<z["arbitrary_budget_gap"])
        for tag,i in zip(("0","1","2","full"),(0,1,2,-1),strict=True):
            need(a[i]==int(x["primal_"+tag]) and y[i]==int(x["outer_upper_"+tag]),"absolute endpoint")
    need(not old and facts==b["summary"] and total==p["summary"],"cohort totals")
    need(total["roots_including_n0"]==facts["n0"]+facts["n_positive"] and
         facts["n_positive"]==facts["tight"]+c["unresolved_roots"]==c["roots"] and
         c["larger_than_common_budget"]==same==113,"counts")
    need(total["rank_flags"]==563500032 and facts["n0_too_wide"]==61,"reported coverage")
    return total


def short():
    a=read("residuals")
    p=read("point_truth")
    attack=read("attacks_fp")["summary"]
    r=read("recovery")
    m=read("measure")
    census=read("census")
    need(len(a["roots"])==r["shapes"]["4-64"]["residuals"]+r["shapes"]["5-64"]["residuals"]==256,"subsets")
    need(sum(x["key"][2] for x in a["roots"])==r["summary"]["budget_witnesses"]==3757,"root budgets")
    need(sum(len(x["open"]) for x in a["roots"])==p["replayed"]==attack["tested"]==815,"points")
    need(sum(sum(x["signs"]) for x in a["roots"])==a["summary"]["words"]==6103480,"residual words")
    need(sum(x["mass"] for x in census.values())==35970351104 and
         sum(x["nonpositive"] for x in census.values())==31371789,"F0 count")
    for name,case in census.items():
        ch=r["shapes"][name]
        need(ch["numeric"]==case["arithmetic"] and ch["joint"]==case["joint"],"paired reconstruction")
        need(sum(case[x] for x in ("individual","joint","arithmetic","search"))==
             case["mass"]-case["nonpositive"]-case["lower"],"loss decomposition")
    need(sum(t["paid_points"] for t in r["shapes"].values())==189,"query count")
    need(sum(t["verified_minimum"] for t in r["shapes"].values())==r["summary"]["point_removals"]==
         m["summary"]["uniform_record_count"]==188,"tight point bounds")
    comp=read("complement")
    signed={z["seed"]:z for z in read("panel")["models"]}
    basis={z["seed"]:z for z in read("bridge")["models"]}
    short_labels={int(z["seed"]):z for z in records("short_audit/models.csv")}
    complete=Counter()
    for case in comp["models"]:
        k=case["seed"]
        t=short_labels.pop(k)
        need(case["certified"]==basis[k]["lower"][-1] and case["order"]==signed[k]["order_sha"],"base set")
        need(case["negative_sha"]==t["labels_sha"] and int(t["nonpositive"])==case["nonpositive"],
             "negative membership")
        need(len(case["ties"])==int(t["ties"]) and
             case["evaluated"]+case["certified"]==case["domain"],"coverage partition")
        complete.update({key:case[key] for key in ("domain","evaluated","certified","near","nonpositive")})
        complete["models"]+=1
        complete["ties"]+=len(case["ties"])
    need(not short_labels and complete==comp["summary"] and
         complete["evaluated"]==137225923 and complete["near"]==11,"complement recomputation")
    cost=sum(len(points) for row in m["additional"] for h,points in row["types"])
    need(len(m["additional"])==7 and 188+cost==198==m["summary"]["any_measure_minimum"],"distribution")
    return dict(domains=sum(x["mass"] for x in census.values()),residuals=256,query_cost=189,
                certificate=188,all_measures=198)


def inventory():
    items={}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path==SEAL or path.suffix in {".pyc",".pyo"} or any(
                name in path.parts for name in ("__pycache__",".pytest_cache")):continue
        need(path.resolve().is_relative_to(ROOT),"external file")
        raw=path.read_bytes()
        items[path.relative_to(ROOT).as_posix()]=[len(raw),sha(raw)]
    return dict(stage="3F.1",status="internal_mathematical_review",prior=ANCHORS,algorithm="SHA256",
                files=len(items),bytes=sum(t[0] for t in items.values()),objects=items)


def main():
    opts=argparse.ArgumentParser()
    group=opts.add_mutually_exclusive_group()
    group.add_argument("--review",action="store_true")
    group.add_argument("--seal",action="store_true")
    mode=opts.parse_args()
    need(len(index(F))==621 and len(index(E))==46829,"upstream inventory")
    print("documents",documents())
    counters()
    print("cohorts",dict(cohorts()))
    print("short",short())
    if mode.review:return
    current=inventory()
    if mode.seal:
        with SEAL.open("xb") as file:file.write(wire(current))
    saved=json.loads(SEAL.read_bytes())
    if current!=saved:
        old,new=saved["objects"],current["objects"]
        diffs=[k for k in sorted(set(old)|set(new)) if old.get(k)!=new.get(k)]
        raise ValueError(("content mismatch",len(diffs),diffs[:8]))
    print("3F.1 inventory",current["files"],current["bytes"],sha(SEAL.read_bytes()))


if __name__=="__main__":main()
