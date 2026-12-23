"""Reconstruct explicit existential witnesses from verified commitments.

Only bound weights and packets are opened. After checking the SHA against the
verified roster we stream a few selected queries, then compare integer and MPFR
directions. This diagnostics file is not used by either end of the proof.
"""
from .batch import HERE,PHASE,put
from ..rankcheck.io import Weights,digest,need
from ..rankcheck.native import machine,Front,np,Exact
from ..rankcheck.exhibit import negative
from ..rankcheck.bounds import parse
from collections import Counter
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json,sys,psutil


class ReplayPoint:
    def __init__(self,w,lib):
        self.w=w
        self.lib=lib
        self.k=w.k
        self.v=w.v
        self.front=lru_cache(1)(lambda q:Front(self.lib,self.w.arrays,q))
        self.prices=lru_cache(1)(lambda f,m:Exact(f).prices(m))
    def close(self):
        self.front.cache_clear()
        self.prices.cache_clear()


def locate(model,packet):
    wanted={}
    for row in packet.splitlines()[1:-2]:
        block=json.loads(row)
        q=block[1]
        f=model.front(q)
        _,roots=parse(model,q,block,f)
        for m,n,flag,_,mat,_ in roots:
            if not flag:continue
            key=q,m,n
            if not n:
                wanted.setdefault("single",(key,[]))
                continue
            wanted.setdefault("whole",(key,[]))
            if "pair" in wanted:continue
            width=(m+7)//8
            for i in range(m):
                bits=int.from_bytes(mat[i*width:i*width+width],"little")
                if bits>>i&1:wanted.setdefault("pure",(key,[i]))
                elif bits:wanted.setdefault("pair",(key,[i,(bits&-bits).bit_length()-1]))
        if len(wanted)==4:break
    return wanted


def one(row,lib):
    path=PHASE/"corpus"/str(row["seed"])
    raw=(path/"interval.bnd").read_bytes()
    need(digest(raw)==row["binding"],"unknown proof")
    w=Weights(path/"model.f32",row["weight"])
    local=ReplayPoint(w,lib)
    facts={}
    for kind,(root,scope) in locate(local,raw).items():
        q,m,n=root
        answer=negative(local,root,scope)
        seq=answer["input"]
        need(seq[-1]==q and max(seq)==m and sum(a<m for a in seq[:-1])==n,"wrong root")
        if scope:need(set(a for a in seq[:-1] if a<m)==set(scope),"wrong support")
        y=local.front(q).run(np.asarray([seq],np.uint8))[0]
        converted=[]
        for j in (answer["rival"],m):
            a,b=float(y[j]).as_integer_ratio()
            converted.append((a<<149)//b)
        need(converted[0]-converted[1]==answer["logit_gap_grid"]>0 and answer["reverse_ticks"]>=16,
             "MPFR comparison")
        facts[kind]=dict(root=root,support=scope,**answer)
    local.close()
    need("pure" in facts and "whole" in facts and
         ("pair" in facts)==bool(row["summary"][6]),"missing obligation on archived model")
    return dict(seed=row["seed"],witnesses=facts)


def group(args):
    i,items=args
    proc=psutil.Process()
    proc.cpu_affinity([proc.cpu_affinity()[2*i%len(proc.cpu_affinity())]])
    with machine() as lib:return [one(entry,lib) for entry in items]


def run(save):
    jobs=json.loads((HERE/"check.json").read_bytes())
    with ProcessPoolExecutor(max_workers=4) as workers:
        rows=[x for part in workers.map(group,[(i,jobs[i::4]) for i in range(4)]) for x in part]
    rows.sort(key=lambda r:r["seed"])
    totals=Counter(k for r in rows for k in r["witnesses"])
    need(len(rows)==208,"roster")
    put(HERE/"probes.json",dict(counts=dict(totals),observations=rows),save)
    print(totals)


if __name__=="__main__":run("--save" in sys.argv)
