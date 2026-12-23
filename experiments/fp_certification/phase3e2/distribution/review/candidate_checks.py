"""Synthetic natural/C/P rows for the pure one_root accounting helper only."""
from collections import Counter
from itertools import permutations,product
from math import comb
import json

from .checks import extract_rank_helpers,graph_policy,family_flag,shifts,support_mass,HERE
from .algorithms import require,support,holds


def one_case(m,n,choices,negative,check,weights):
    omega=tuple(weights)
    degree=[]
    for a in range(m):
        if 1<<a in negative:
            degree.append(-1)
        else:
            degree.append(sum(((1<<a)|(1<<b)) not in negative for b in range(m)
                              if 1<<b in negative))
    caps=[i+e for i,e in enumerate(sorted(x for x in degree if x>=0),1)]
    rows=[degree,caps+[-1]*(m-len(caps))]
    positive=[]
    for i,pi in enumerate(choices):
        latest={e:max(pi.index(t) for t in range(m) if e>>t&1) for e in omega}
        blocked={latest[e] for e in negative}
        available=sum(1<<e for e in omega if latest[e] not in blocked)
        positive.append(available)
        if i:rows.append(list(pi))
        rows.append([int(r not in blocked) for r in range(m)])
    k=n+2
    trial=check(rows,m,n,k)
    factor=comb(k-1,n)
    def mass(g):return factor*support_mass(g,weights)
    natural=positive[0]
    winner=max(range(3),key=lambda j:mass(positive[j]))
    best=positive[winner]
    kept=max(mass(g) for g in positive if not natural&~g)
    expect=dict(initial=mass(natural),best=mass(best),added=mass(best&~natural),
                lost=mass(natural&~best),preserved=kept,uniform_winner=winner,
                improved=int(mass(best)>mass(natural)),strict_preserved=int(kept>mass(natural)))
    for key,val in expect.items():require(trial[key]==val,"candidate census "+key)
    if trial["counterexample"]:
        e=sum(1<<x for x in trial["counterexample"])
        require(natural&~best&(1<<e),"missing actual input")
    if trial["attainable"]:
        require(all(not g&~best for g in positive),"alleged universal candidate")
    return bool(trial["counterexample"])


def run():
    env,digest=extract_rank_helpers()
    count=Counter()
    for m in range(1,5):
        for n in range(1,5):
            weights=shifts(m,n)
            order=list(permutations(range(m)))
            choices=(order[0],order[-1],order[len(order)//3])
            for mask in range(1<<len(weights)):
                negative={e for j,e in enumerate(weights) if (mask>>j)&1}
                count["actual_loss"]+=int(one_case(m,n,choices,negative,env["one_root"],weights))
                count["candidate_triples"]+=1
                count["all_word_occurrences"]+=m**n
    return dict(synthetic=count,ranks_sha256=digest)


if __name__=="__main__":
    doc=json.dumps(run(),indent=2,sort_keys=True)+"\n"
    path=HERE/"candidate_checks.json"
    if path.exists():require(path.read_text(encoding="utf8")==doc,"check drift")
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(doc)
    print(doc)
