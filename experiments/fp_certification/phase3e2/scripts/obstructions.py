"""Cross-check two independent Bellman recurrences and explicit primal trees."""
import argparse,json
from pathlib import Path
from itertools import combinations
from random import Random
from ..verification.matrix import check,matching_loss,exact
from ..rectangles import construct, loss
from .restore import verify, ROOT


def run(max_size=12,small=3):
    tests=grids=places=trees=0
    rng=Random(20261222)
    for m in range(1,max_size+1):
        for n in range(m,max_size+1):
            for s in range(m+1):
                for b in range(2*s+2):
                    val=loss(m,n,s,b)
                    dp=matching_loss(m,n,s,b)
                    verify(dp==val,(m,n,s,b,val,dp))
                    diag=[(i,i) for i in range(s)]
                    k,v=check(m,n,diag,construct(m,n,diag,b))
                    verify(k<=b and v==dp,("matching primal",m,n,s,b,k,v,dp))
                    ob=[divmod(i,n) for i in rng.sample(range(m*n),s)]
                    k,v=check(m,n,ob,construct(m,n,ob,b))
                    verify(k<=b and v<=val,("primal",m,n,s,b,k,v,val))
                    tests+=1
    for m in range(1,small+1):
        for n in range(m,small+1):
            for s in range(m+1):
                mx=[0]*(2*s+2)
                for e in combinations([(i,j) for i in range(m) for j in range(n)],s):
                    places+=1
                    vals=exact(m,n,e,2*s+1)
                    mx=list(map(max,mx,vals))
                    for b,d in enumerate(vals):
                        c,t=check(m,n,e,construct(m,n,e,b))
                        verify(c<=b and d<=t<=loss(m,n,s,b),("direct",m,n,e,b,c,d,t))
                        trees+=1
                verify(mx==[loss(m,n,s,b) for b in range(2*s+2)],("max",m,n,s,mx))
                grids+=1
    return dict(max_shape=max_size,tiny_shape=small,matching_parameters=tests,arbitrary_shapes_s=grids,
                explicit_masks=places,explicit_mask_budget_checks=trees,seed=20261222)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--max",type=int,default=12)
    p.add_argument("--small",type=int,default=3)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    stats=run(args.max,args.small)
    print(stats)
    if args.save:
        path=ROOT/"results"/"obstructions.json"
        path.parent.mkdir(exist_ok=True)
        with path.open("x",encoding="utf8") as f:json.dump(stats,f,indent=2)
