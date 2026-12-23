"""Offline proof-size audit in the frozen signed-point information model.

Prune the weight-only point transcript by rechecking the two endpoint curves.
For an independent LOWER bound only, change one unresolved support status at
a time in the reference. Failure of the two bounds to coincide is an error
for this archived study, not a claimed general theorem about irredundancy.
"""
from collections import Counter
from .base import OUT,wire,h,archive,need
from .quotient import engine
import json,gzip,sys,psutil


def indexed(path):
    rows=json.loads(gzip.decompress((OUT/path).read_bytes()))
    out={(r["seed"],r["q"],r["m"],r["n"]):r for r in rows}
    need(len(rows)==len(out)==256,"proof roots")
    return out


def prune(solve,signs,proofs):
    results=[]
    for key,p in proofs.items():
        s=signs[key]
        m,n=key[-2:]
        initial=[set(s["inner"]),set(s["outer"])]
        cache={}
        def curve(edges):
            code=tuple(sorted(edges))
            if code not in cache:cache[code]=solve(m,n,code)[0]
            return cache[code]
        kept={u:rows for u,rows in p["history"]}
        def sufficient(rules):
            lo,hi=map(set,initial)
            for face,rows in rules.items():
                if rows[-1][2]>0:lo.remove(face)
                else:hi.add(face)
            return curve(lo)==curve(hi)==p["optimum"]
        need(sufficient(kept),"starting transcript")
        for u,_ in p["history"]:
            test=kept.copy()
            del test[u]
            if sufficient(test):kept=test
        # One adverse point suffices. Removing preceding strict positives within
        # the same type leaves its label and the endpoint test unchanged.
        payload=[[u,rows if rows[-1][2]>0 else rows[-1:]] for u,rows in sorted(kept.items())]
        need(sufficient(dict(payload)),"stripped transcript")
        results.append(dict(key=key,kept=payload,points=sum(len(x) for _,x in payload),
                            original=p["work"]["exact_points"]))
    return results


def assess(solve,signs,proofs,records):
    truth=indexed("optimal/roots.gz")
    summary=Counter()
    witness=[]
    for r in records:
        key=tuple(r["key"])
        true=set(truth[key]["edges"])
        s=signs[key]
        target=proofs[key]["optimum"]
        require=set()
        alternatives=[]
        for u in sorted(set(s["inner"])-set(s["outer"])):
            new=solve(*key[-2:],sorted(true^{u}))[0]
            if new!=target:
                b=next(i for i,(a,c) in enumerate(zip(target,new,strict=True)) if a!=c)
                alternatives.append([u,b,target[b],new[b]])
                require.add(u)
        need(require=={u for u,rows in r["kept"]},"pivotal lower bound not tight")
        lower=0
        for u,rows in r["kept"]:
            if u in true:
                need(len(rows)==1 and rows[-1][2]<=0,"adverse certificate")
                summary["negative_types"]+=1
                lower+=1
            else:
                # The signed-only scan guarantees these are ALL undecided members
                # of this type. Omitting any one allows the type to be obstructed.
                need(all(v[2]>0 for v in rows) and rows,"positive certificate")
                summary["positive_types"]+=1
                summary["positive_points"]+=len(rows)
                lower+=len(rows)
        need(lower==r["points"],"point lower bound")
        summary["point_minimum"]+=lower
        summary["needed_types"]+=len(require)
        summary["original_points"]+=r["original"]
        summary["types_tested"]+=len(s["inner"])-len(s["outer"])
        summary["roots"]+=1
        if r["original"]>lower:summary["shrunk_roots"]+=1
        witness.append(dict(**r,necessary=alternatives))
    return witness,summary


def run(save):
    p=psutil.Process()
    p.cpu_affinity([p.cpu_affinity()[-1]])
    signs=indexed("supports/signs.gz")
    proofs=indexed("refinement/proofs.gz")
    need(set(signs)==set(proofs),"support keys")
    with engine() as solve:
        reduced=prune(solve,signs,proofs)
        witness,summary=assess(solve,signs,proofs,reduced)
    d=OUT/"refinement"
    payload=wire(witness)
    archive(d/"point_minimum.gz",gzip.compress(payload,mtime=0),save)
    archive(d/"point_minimum.json",wire(dict(summary=summary,sha=h(payload))),save)
    print(summary)


if __name__=="__main__":run("--save" in sys.argv)
