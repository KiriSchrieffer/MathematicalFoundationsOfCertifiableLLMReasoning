"""Post-generation decomposition on all 128 labelled short panels.

The bottleneck is resolved exactly ONLY for roots not already pinned down by
the label-free interval theorem. No reference-derived ordering is deployed.
"""
from collections import Counter
import csv,gzip,sys,json,psutil
from .base import OUT,SHAPES,wire,archive,need,csv_bytes
from . import quotient,terminal,all_budgets
from .checks import brute,subsets


def records(name):
    with (OUT/name/"models.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    out={int(row["seed"]):row for row in rows}
    need(len(out)==len(rows),"record keys")
    return out


def challenge(solve):
    tests=0
    for m,n in [(1,1),(2,1),(2,2),(3,2),(3,3),(4,2)]:
        H=subsets(m,n)
        for j in range(1<<len(H)):
            edges=[a for i,a in enumerate(H) if j>>i&1]
            got,_,_=solve(m,n,edges)
            need(got==brute(m,n,edges),"direct literal words")
            tests+=1
    for m,n in [(18,2),(24,3),(31,4),(63,1)]:
        for a in [[],[1],[1,2],[(1<<m)-1 if m<=n else (1<<n)-1]]:
            vals,_,_=solve(m,n,a)
            if a and len(a)==1:
                need(vals[-1]==m**n-len_one(a[0],n),"one forbidden set")
            tests+=1
    try:quotient.encoding(3,[1,2,5],[[0,1],[2]])
    except ValueError:pass
    else:raise ValueError("incomplete orbit accepted")
    return tests


def len_one(edge,n):
    j=edge.bit_count()
    return j**n-(j-1)**n


def run(save):
    proc=psutil.Process()
    proc.cpu_affinity([proc.cpu_affinity()[-1]])
    primal=records("bracket")
    all_bounds=records("all_budgets")
    individuals=records("attainable")
    key=lambda r:(r["seed"],r["q"],r["m"],r["n"])
    signs=json.loads(gzip.decompress((OUT/"supports"/"signs.gz").read_bytes()))
    signs={key(p):p for p in signs}
    need(len(signs)==256,"signed profiles")
    ledger=[]
    summary=[]
    checks=Counter()
    with quotient.engine() as solve,all_budgets.engine() as position:
        checks["challenges"]=challenge(solve)
        for reference,residual in terminal.groups():
            seed=int(reference["seed"])
            basis=primal[seed]
            whole=all_bounds[seed]
            fixed=int(basis["primal_full"])
            M=int(reference["misses"])
            f=Counter(dict(roots=len(residual),domain=0,pure_at_winner=0,better_of_three=0,
                             solver=0,numerical=0,outer_relaxation=0,position_relaxation=0,
                             max_solver=0,max_numerical=0,max_total=0,max_signed=0,max_oracle_width=0,
                             max_original=0,unknown=0,sign_changed=0,reverse_slack=0,search_changed=0,
                             sign_any=0,reverse_any=0,search_any=0))
            obj=json.loads(gzip.decompress((OUT/"profiles"/f"{seed}.gz").read_bytes()))
            for r,entry in zip(residual,obj["roots"],strict=True):
                q,m,n,flag,upper,*candidates=entry
                need((q,m,n)==(r["q"],r["m"],r["n"]),"scope")
                mult=r["mult"]
                signs0=signs.pop(key(r))
                inner=set(signs0["inner"])
                outer=set(signs0["outer"])
                actual=set(r["edges"])
                need(outer<=actual<=inner,"unverified label relation")
                pos,neg,open_=signs0["labels"]
                need(neg<=r["nonpositive"]<=neg+open_ and pos+neg+open_==mult*m**n,"reference volume")
                f["domain"]+=mult*m**n
                f["unknown"]+=open_
                table={}
                curves={}
                for label,family in (("inner",inner),("truth",actual),("outer",outer)):
                    cached=frozenset(family)
                    if cached not in table:
                        table[cached]=solve(m,n,sorted(family))
                        checks["unique_families"]+=1
                        checks["canonical" if m>17 else "labelled"]+=1
                    values,states,classes=table[cached]
                    checks["states_"+label]+=states
                    checks["max_states"]=max(checks["max_states"],states)
                    curves[label]=dict(values=values,groups=classes)
                I,C,O=[curves[a]["values"] for a in ("inner","truth","outer")]
                L=[max(c) for c in zip(*(position(m,n,p) for p in candidates),strict=True)]
                U=list(position(m,n,upper))
                if flag:U[0]=0
                need(U[-1]==r["signed_upper"] and L[-1]==r["deployed"] and
                     r["true_deployed_order"]<=r["best_of_three"]<=C[-1],"witness")
                f["pure_at_winner"]+=mult*(r["true_deployed_order"]-r["deployed"])
                f["better_of_three"]+=mult*(r["best_of_three"]-r["true_deployed_order"])
                for a,b,c,d,e in zip(L,I,C,O,U,strict=True):
                    need(0<=a<=b<=c<=d<=e<=m**n and mult*c<=mult*m**n-r["nonpositive"],"order")
                    checks["budget_rows"]+=1
                for field,high,low in [("solver",I,L),("numerical",C,I),
                            ("outer_relaxation",O,C),("position_relaxation",U,O)]:
                    f[field]+=mult*(high[-1]-low[-1])
                for field,high,low in [("max_solver",I,L),("max_numerical",C,I),("max_total",C,L),
                             ("max_signed",O,L),("max_oracle_width",O,I),("max_original",U,L)]:
                    f[field]+=mult*max(a-b for a,b in zip(high,low,strict=True))
                for label,yes in (("sign_changed",C[-1]!=I[-1]),("reverse_slack",O[-1]!=C[-1]),
                                    ("search_changed",L[-1]!=I[-1]),("sign_any",C!=I),
                                    ("reverse_any",O!=C),("search_any",L!=I)):
                    f[label]+=int(yes)
                ledger.append(dict(**r,lo=L,hi=U,**curves))
            measured=f["solver"]+f["numerical"]
            P=int(reference["strict"])
            individual=int(individuals[seed]["individual"])
            J=M-individual-measured
            need(f["max_original"]==int(whole["epsilon"]) and
                 measured+f["outer_relaxation"]+f["position_relaxation"]==int(basis["outer_upper_full"])-fixed,
                 "original gaps")
            need(f["pure_at_winner"]==int(reference["pure"]) and
                 int(individuals[seed]["joint_lower"])<=J<=int(individuals[seed]["joint_upper"]) and
                 int(reference["min_arithmetic"])<=f["numerical"]<=int(reference["max_arithmetic"]) and
                 f["solver"]<=int(reference["max_search"]),"loss attribution")
            need(measured<=f["max_total"]<=f["max_signed"]<=f["max_original"],"envelope")
            need(P==fixed+f["solver"]+f["numerical"]+J+individual,"exact identity")
            summary.append(dict(shape=basis["shape"],seed=seed,weights=basis["weights"],inputs=int(basis["domain"]),
                        strict=P,delivered=fixed,missing=M,individual=individual,joint=J,syntax=M-measured,
                        inner_optimum=fixed+f["solver"],semantic_optimum=fixed+measured,
                        semantic_gain=measured,**f))
    need(not signs and len(ledger)==256 and len(summary)==128,"full short archive")
    panels={}
    for shape,total in SHAPES[:2]:
        sub=[r for r in summary if r["shape"]==shape]
        need(len(sub)==total,"shape")
        sums={k:sum(row[k] for row in sub) for k,v in sub[0].items() if type(v) is int and k!="seed"}
        sums["n"]=total
        for k in ("solver","numerical","semantic_gain","max_total","max_signed","max_original","max_oracle_width"):
            sums[k+"_mean_pp"]=100*sums[k]/sums["inputs"]
            sums[k+"_positive_models"]=sum(row[k]>0 for row in sub)
            sums[k+"_maximum_pp"]=100*max(row[k]/row["inputs"] for row in sub)
            sums[k+"_within_001pp"]=sum(10000*row[k]<=row["inputs"] for row in sub)
        panels[shape]=sums
    folder=OUT/"optimal"
    archive(folder/"models.csv",csv_bytes(summary),save)
    archive(folder/"roots.gz",gzip.compress(wire(ledger),mtime=0),save)
    archive(folder/"summary.json",wire(dict(checks=dict(checks),panels=panels)),save)
    print(checks)
    for shape,values in panels.items():
        print(shape,{k:values[k] for k in ("individual","joint","solver","numerical","semantic_gain",
                    "max_total_mean_pp","max_signed_mean_pp","max_original_mean_pp","max_original_within_001pp",
                    "max_signed_within_001pp","max_total_within_001pp")})


if __name__=="__main__":run("--save" in sys.argv)
