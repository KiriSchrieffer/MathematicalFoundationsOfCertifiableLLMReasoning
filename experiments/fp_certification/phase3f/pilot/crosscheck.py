"""Unseal reference after the no-label run, compare every residual and replay rank words.

Attainability is recomputed by explicit final-letter choices on the 256
residual roots, using the all-measure containment lemma for the remainder.
"""
from collections import Counter
from itertools import combinations
from math import comb
import csv,json,gzip,sys,psutil
from .base import OUT,PANEL,cohort,oldfile,wire,archive,need,np
from .checks import brute
from ...phase3e2.analysis.review_timing.evidence import member_ids


def read(category,file):
    return json.loads(gzip.decompress((OUT/category/file).read_bytes()))


def literal(m,n,bad):
    # Surjections j! S(n,j) for 1<=n<=4, using a recurrence instead of inclusion-exclusion.
    T=[1,0,0,0,0]
    for _ in range(n):T=[0]+[j*(T[j-1]+T[j]) for j in range(1,5)]
    good=total=cases=0
    for length in range(1,n+1):
        for chars in combinations(range(m),length):
            total+=T[length]
            cases+=1
            # Try the possible last symbols, with the other characters of this
            # support put immediately before it and no other predecessors.
            for last in chars:
                leading=[v for v in chars if v!=last]
                safe=True
                for j in range(len(leading)+1):
                    if any((1<<last)+sum(1<<t for t in s) in bad for s in combinations(leading,j)):
                        safe=False
                        break
                if safe:
                    good+=T[length]
                    break
    need(total==m**n,"root cardinality")
    return good,cases


def proof(m,n,order,word,edges,b,score):
    need(len(word)==m and set(word)<={0,1} and sorted(order)==list(range(m)),"rank syntax")
    ids={1<<a:j for j,a in enumerate(order)}
    touched=set()
    for z in edges:
        top=-1
        while z:
            a=z&-z
            z-=a
            top=max(top,ids[a])
        touched.add(top)
    need(all(word[j]==0 for j in touched),"bad rank")
    changes=sum(j>0 and word[j]!=word[j-1] for j in range(m))
    need(changes<=b,"cost")
    accounted=0
    for j in range(m):
        if word[j]:accounted+=(j+1)**n-j**n
    need(accounted==score,"quantity")


def verify(save):
    proc=psutil.Process()
    proc.cpu_affinity([proc.cpu_affinity()[-1]])
    entries={e["seed"]:e for e in cohort()}
    key=lambda r:(r["seed"],r["q"],r["m"],r["n"])
    proofs=read("refinement","proofs.gz")
    opt={key(r):r for r in read("optimal","roots.gz")}
    signed={key(r):r for r in read("supports","signs.gz")}
    need(len(opt)==len(proofs)==len(signed)==256,"associated records")
    with (OUT/"optimal"/"models.csv").open(encoding="utf8") as f:
        summary={int(r["seed"]):r for r in csv.DictReader(f)}
    need(len(summary)==128,"models")
    gain=Counter()
    joint=Counter()
    report=Counter()
    prev=0
    for p in proofs:
        b=opt.pop(key(p))
        g=signed.pop(key(p))
        seed,q,m,n=key(p)
        mult=b["mult"]
        bad=set(b["edges"])
        if prev!=seed:
            e=entries[seed]
            path=PANEL/"proof"/e["shape"]/str(seed)
            audit=json.loads(oldfile(path/"audit.json"))
            need(p["weights"]==audit["weights"]==summary[seed]["weights"] and audit["entry"]==e,"binding")
            ids,ties=member_ids(path,int(e["shape"][0]),audit)
            prev=seed
        hard,soft=set(g["inner"]),set(g["outer"])
        need(p["initial_lower"]==b["inner"]["values"] and p["initial_upper"]==b["outer"]["values"]
             and p["signed_trace"]==g["trace"],"signed result")
        seen=set()
        for z,records in p["history"]:
            need(z in hard-soft and records,"inspect an unknown type")
            for j,(x,rival,s,_) in enumerate(records):
                need(len(x)==int(p["shape"][0]) and x[-1]==q and max(x)==m and
                    sum(t<m for t in x[:-1])==n and sum(1<<t for t in set(x[:-1]) if t<m)==z,"point")
                code=0
                for t in x:code=64*code+t
                need(code not in seen and rival!=m and 0<=rival<64,"point identity")
                seen.add(code)
                pos=np.searchsorted(ids,code)
                expected=0 if code in ties else (-1 if pos<len(ids) and int(ids[pos])==code else 1)
                need(s==expected and (s>0 or j==len(records)-1),"unsealed label")
                report["point_signs"]+=1
            if records[-1][2]>0:hard.remove(z)
            else:soft.add(z)
        need(sorted(hard)==p["final_lower_edges"] and sorted(soft)==p["final_upper_edges"] and
             soft<=bad<=hard,"updated support bracket")
        need(p["optimum"]==b["truth"]["values"] and len(p["witnesses"])==m,"ideal optimum")
        for budget,(order,word) in enumerate(p["witnesses"]):
            score=p["optimum"][budget]
            proof(m,n,order,word,hard,budget,score)
            proof(m,n,order,word,bad,budget,score)
            report["budget_witnesses"]+=1
            try:proof(m,n,order,word,bad,budget,score+1)
            except ValueError:report["altered_counts_rejected"]+=1
            else:raise ArithmeticError("score forgery")
        attainable,attempts=literal(m,n,bad)
        report["explicit_supports"]+=attempts
        gain[seed]+=(attainable-b["deployed"])*mult
        joint[seed]+=(attainable-p["optimum"][-1])*mult
        report["roots"]+=1
    need(not opt and not signed,"missing proof")
    for seed,r in summary.items():
        need(int(r["missing"])-gain[seed]==int(r["individual"]) and joint[seed]==int(r["joint"]),
             "independent decomposition")
        report["decompositions"]+=1
    lower=brute(4,3,[1,4,7,8,11])
    upper=brute(4,3,[4,7,8,11])
    need(lower==[0,1,19,19] and upper==[0,8,19,19],"equality at saturation")
    data=dict(checks=dict(report),counterexample=dict(inner=lower,outer=upper))
    archive(OUT/"refinement"/"crosscheck.json",wire(data),save)
    print(data)


if __name__=="__main__":verify("--save" in sys.argv)
