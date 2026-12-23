"""Delete every submitted necessary point and recompute the two endpoint problems.

Only the new packets and the bound model bits are used. No truth-table dependency.
"""
from collections import Counter
from collections import defaultdict
from copy import deepcopy
import json,sys
from .batch import PHASE,HERE,put
from ..rankcheck.io import need,Weights,digest
from ..rankcheck.native import Model,runtime
from ..rankcheck.scans import residual
from ..rankcheck.extensions import Local
from ..rankcheck.logic import Meter


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()][1:-2]


def recompute(w,key,raw,claims,mode,stats):
    # Run the checked transcript with one revealed member withheld.
    # A partial positive class still permits a negative completion.
    local=Local(w,key,raw,Meter(),Counter())
    for step in claims:
        local.query(step,False)
    J0,K0=local.J,local.K
    J,K=local.weak,local.strong
    truth=local.values(J)[0]
    need(truth==local.values(K)[0],"unresolved starting certificate")
    stats["roots"]+=1
    records=[]
    for i,(a,lines) in enumerate(claims):
        for j,item in enumerate(lines):
            entries=deepcopy(claims)
            entries[i][1].pop(j)
            if not entries[i][1]:entries.pop(i)
            left,right=set(J0),set(K0)
            for h,visible in entries:
                if any(y[2]!=1 for y in visible):right.add(h)
                elif len(visible)==len(raw[2][h]):left.remove(h)
            if mode=="all":
                # Produce a concrete support and a possible last label witnessing
                # loss of identifiability under a point mass. No use of H.
                covered=0
                for edge in right:
                    if edge&a==edge:covered|=edge
                need(a in left and a!=covered,"redundant all-distribution sign")
                token=(a&~covered)&-(a&~covered)
                witness=[a,token.bit_length()-1]
            else:
                weaker=local.values(left)[0]
                optimistic=local.values(right)[0]
                diff=[b for b,(x,y) in enumerate(zip(weaker,optimistic)) if x<y]
                need(bool(diff),"nonpivotal uniform record")
                b=diff[0]
                witness=[b,weaker[b],optimistic[b]]
            records.append([list(key),a,item[0],witness])
            stats["deletions"]+=1
            stats["partial_positive"]+=int(len(lines)>1)
            stats["positive"]+=int(item[2]==1)
            stats["negative"]+=int(item[2]!=1)
    return records


def run(save):
    check=json.loads((HERE/"supplements.json").read_bytes())
    ledger={}
    totals=defaultdict(Counter)
    with runtime() as rt:
        for row in check:
            seed=row["seed"]
            loc=PHASE/f"corpus/{seed}"
            w=Weights(loc/"model.f32",row["weight"])
            data={}
            for name in ("min","sym","all"):
                f=loc/f"{name}.x"
                need(digest(f.read_bytes())==row["extensions"][name]["sha"],"not the verified packet")
                data[name]=read(f)
            if not data["min"]:continue
            net=Model(w,rt)
            last=None
            results=defaultdict(list)
            for p,r,t in zip(data["min"],data["sym"],data["all"],strict=True):
                need(p==r and p[:6]==t[:6],"unmatched modes")
                q,m,n=key=tuple(r[1:4])
                if (q,m)!=last:
                    front=net.front(q)
                    table=net.prices(front,m)
                    last=q,m
                raw=residual(table,w.k,key)
                need(raw[4]==p[5],"changed input partition")
                for mode,entry in (("min",p),("all",t)):
                    results[mode].extend(recompute(w,key,raw,entry[6],mode,totals[mode]))
            ledger[str(seed)]=dict(results)
    need(totals["min"]["deletions"]==188 and totals["all"]["deletions"]==198,"deletion audit")
    put(HERE/"point_attack.json",dict(summary=dict(totals),witnesses=ledger),save)
    print(dict(totals))


if __name__=="__main__":run("--save" in sys.argv)
