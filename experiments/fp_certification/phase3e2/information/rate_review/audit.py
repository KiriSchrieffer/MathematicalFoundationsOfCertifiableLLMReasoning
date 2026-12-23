"""Reproduce all adversarial-rate checks with one processor and no learned data."""
from collections import Counter,deque
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from math import factorial
from pathlib import Path
import argparse,json,psutil

from . import local, game
from .local import check


HERE=Path(__file__).resolve().parent


def direct(r,N,s,L):
    # All labeled obstacle sets of exactly the stated cardinality.
    worst=[0]*(r*(N-1)+1)
    population=0
    for obstacles in combinations(range(r*N),s):
        points=set(obstacles)
        line=deque(set(range(i*N,i*N+N)) for i in range(r))
        line=deque(t for t in line if t&points)
        volume=len(line)*N
        path=[volume]
        while line:
            selected=sorted(line.popleft())
            if len(selected)==1:
                continue
            width=len(selected)//L
            groups=[set(selected[i:i+width]) for i in range(0,len(selected),width)]
            # Fixed deterministic tie rule; the game DP independently checks
            # adversarial answers. Remaining original parts are never regrouped.
            while len(groups)>=2:
                i=next(i for i,t in enumerate(groups) if t&points)
                line.append(groups.pop(i))
                if not any(t&points for t in groups):
                    volume-=sum(map(len,groups))
                    groups.clear()
                path.append(volume)
            if groups:
                line.append(groups.pop())
        check(volume==s,"full recovery")
        for b in range(len(worst)):
            worst[b]=max(worst[b],path[min(b,len(path)-1)])
        population+=1
    return population,worst


def records():
    stats=Counter()
    for r,L,D in ((1,2,3),(2,2,3),(1,3,2),(2,3,2),(1,4,2)):
        N=L**D
        for s in range(r,5):
            places,trace=direct(r,N,s,L)
            abstract=game.ordered_bfs(r,s,L,D,len(trace)-1)
            check(trace==abstract,("labelled BFS",r,L,D,s,trace,abstract))
            stats["placements"]+=places
            stats["stops"]+=len(trace)
    return dict(stats)


def boundary():
    # Rebalancing the complement of an occupied class is another algorithm.
    hidden={0,3,5}
    root=[tuple(range(i,i+3)) for i in (0,3,6)]
    first=root.pop(0)
    check(hidden.intersection(first) and hidden.intersection(sum(root,())),"first reply")
    fixed=[first,*[r for r in root if hidden.intersection(r)]]
    remaining=sum(root,())
    chosen=remaining[:2]
    complement=remaining[2:]
    check(hidden.intersection(chosen) and hidden.intersection(complement),"second reply")
    modified=[first,chosen,complement]
    check(sum(map(len,fixed))==6 and sum(map(len,modified))==9 and max(map(len,modified))>3,"regrouping")
    loe=sum(F(1,factorial(j)) for j in range(9))
    lol=sum(2*F(1,3)**(2*j+1)/(2*j+1) for j in range(4))
    bound=2/(loe*lol*(1-4*lol/7))
    check(bound==F(51677588560500,29401228771339)<F(879,500),"binary coefficient")
    return dict(initial=9,hidden=sorted(hidden),after_two_original=fixed,after_two_rebalanced=modified,
                coefficient_upper=str(bound))


def run():
    sources={f:sha256((HERE/f).read_bytes()).hexdigest() for f in ("local.py","game.py","audit.py")}
    result=dict(sources=sources,local=local.run(),dynamic=game.tests(),labeled=records(),
                boundary=boundary())
    return json.loads(json.dumps(result))


if __name__=="__main__":
    psutil.Process().cpu_affinity([18])
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    result=run()
    out=HERE/"results.json"
    if p.parse_args().write:
        with out.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(result,stream,ensure_ascii=False,indent=2)
            stream.write("\n")
    check(result==json.loads(out.read_bytes()),"receipt changed")
    print(result)
    info=psutil.Process().memory_info()
    print("peak",getattr(info,"peak_wset",info.rss))
