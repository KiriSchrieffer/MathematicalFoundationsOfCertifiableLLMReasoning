"""Exact F3/F4 and actual-denominator comparisons on frozen 3E signal trees.

Candidates are selected by model-only proved bounds. Status and failure
sets are consulted only after each comparison. These are historical
counterfactuals on the SAME tree, not runtimes of a new policy.
"""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import numpy as np

from ...phase3c import arithmetic as fp
from ...phase3c.checker import Kernel,require,dot
from ...phase3e.worker import ROOT,load,frozen,read
from ...phase3d2.experiment import wire

I=fp.ONE
RESULTS=Path(__file__).resolve().parent/"results"
POLICY="signal"
TICK=1 << 44
PROJECTION=2112


def cid(x):
    return ((x[0]*64+x[1])*64+x[2])*64+x[3]


class Gaps:
    def __init__(self,w):
        self.k=k=Kernel(w)
        self.unit=1<<(k.drop+40)
        self.scale=self.unit//(I<<k.shift)
        c=k.coeff
        # Both |Delta| and |U_m|+|U_j| are bounded by 2 max_c |U_c|.
        top=[2*max(map(abs,row)) for row in w["U"]]
        mag=max(dot(list(map(abs,v)),top) for v in k.r)
        self.Cmax=(c[1]+c[2])*mag+dot(c[7:7+k.d],top)+dot(c[7+k.d:],top)+c[3]
        self.Emax=(c[5]+c[6])*max(dot(z,top) for layer in k.z for z in layer)
        self.amax=c[0]*mag+self.Cmax
        # Both caps are rounded upward at 44 bits.
        loss=I*sum(self.Cmax*u+(self.Emax<<k.shift) for l,u in k.ends)
        change=I*self.amax*sum(u-l for l,u in k.ends)
        self.loss=(loss*TICK+self.unit-1)//self.unit
        self.change=(change*TICK+self.unit-1)//self.unit
        self.direct=lru_cache(256)(self._direct)
        self.slot=lru_cache(8192)(self._slot)

    def _direct(self,q,m):
        k=self.k
        rows=[]
        for j,(delta,_,_) in enumerate(k.direction(m)):
            a=k.coeff[0]*dot(k.r[q],delta)
            y=k.alpha(q,m)[0][j]
            alpha,r=divmod(y,k.ends[0][int(y<0)])
            C=a-alpha
            require(not r and 0<=C<=self.Cmax and abs(alpha)<=self.amax,"C range")
            rows.append((a,C,alpha))
        return rows

    def _slot(self,i,t,m):
        k=self.k
        data=[]
        for j,((delta,_,_),beta) in enumerate(zip(k.direction(m),k.beta(m,i,t),strict=True)):
            b=k.coeff[4]*dot(k.vo[i][t],delta)<<k.shift
            E=b-beta
            require(0<=E<=self.Emax<<k.shift,"E range")
            data.append((b,E,beta))
        return data

    def exact(self,axes,with_actual):
        k=self.k
        m=max(map(max,axes));q=axes[-1][0]
        require(max(map(min,axes))==m and len(axes[-1])==1,"label varying")
        scores=[[k.scores[q][i][t] for t in opts] for i,opts in enumerate(axes)]
        M=max(map(max,scores))
        require(M==max(map(min,scores)),"score pivot varying")
        hs=[[fp.exp_neg(fp.rn(s-M)) for s in row] for row in scores]
        paths=[[self.slot(i,t,m) for t in opts] for i,opts in enumerate(axes)]
        directions=[]
        for off,(a,C,alpha) in enumerate(self.direct(q,m)):
            j=off+int(off>=m)
            sig=err=shared=joint=osc=deficit=0
            signal_path=[]; penalty_path=[]; joint_path=[]
            states={0:0}
            for i,(lo,hi) in enumerate(k.ends):
                sigd=lo if a>=0 else hi
                jd=lo if alpha>=0 else hi
                costs=[]
                current={}
                for h,table in zip(hs[i],paths[i],strict=True):
                    b,E,beta=table[off]
                    g=h*(a*sigd+b)
                    e=h*(C*hi+E)
                    f=h*(alpha*jd+beta)
                    diff=h*(hi-lo)*min(max(0,a),C)
                    require(f==g-e+diff,"sign cancellation")
                    costs.append((g,e,f))
                    if with_actual:
                        for den,previous in states.items():
                            nextden=fp.rn(den+h)
                            val=previous+h*beta
                            if nextden not in current or val<current[nextden]:
                                current[nextden]=val
                states=current
                g,e,f=zip(*costs,strict=True)
                sig+=min(g)
                err+=max(e)
                shared+=min(x-y for x,y in zip(g,e,strict=True))
                joint+=min(f)
                osc+=max(e)-min(e)
                deficit+=max(hs[i])*(hi-lo)*min(max(0,a),C)
                signal_path.append(axes[i][g.index(min(g))])
                penalty_path.append(axes[i][e.index(max(e))])
                joint_path.append(axes[i][f.index(min(f))])
            sep=sig-err
            require(0<=shared-sep<=osc and 0<=joint-shared<=deficit,"decomposition")
            require(err*TICK<=self.loss*self.unit,"model loss cap")
            actual=None
            if with_actual:
                actual=min(cost+(alpha*den<<k.shift) for den,cost in states.items())
                require(0<=actual-joint and (actual-joint)*TICK<=self.change*self.unit,
                        "denominator cap")
            directions.append(dict(rival=j,signal=sig,penalty=err,F3=sep,shared=shared,
                    F4=joint,actual=actual,osc=osc,sign_cap=deficit,
                    sig_path=signal_path,err_path=penalty_path,joint_path=joint_path))
        return directions

    def audit(self,row, stats):
        root,depth,axes,base,combined,pop,ft,gt=row
        require((ft>=16)==bool(base),"archive flag")
        # Full classification of exact signs. A positive projected F4 is
        # positive in exact arithmetic; a non-positive projection needs an audit.
        if base and gt>self.loss:
            stats["accepted_signal_sufficient"]+=1
            return None
        if not base and ft+PROJECTION+self.change<=0:
            stats["nonpositive_after_actual_D"]+=1
            return None
        stats["checked_accept" if base else "checked_reject"]+=1
        stats["directions"]+=63
        ds=self.exact(axes,not base)
        minima={key:min(item[key] for item in ds)
                for key in ("signal","F3","shared","F4") + (() if base else ("actual",))}
        for name,tick in (("F4",ft),("signal",gt)):
            diff=minima[name]*TICK-tick*self.unit
            require(0<=diff<=PROJECTION*self.unit,"projection")
        if minima["F4"]>0 and not base:
            stats["projection_positive"]+=1
        if minima["F3"]<minima["shared"]:
            stats["token_gap"]+=1
        if minima["shared"]<minima["F4"]:
            stats["shared_factor_gap"]+=1
        if minima["F3"]<=0<minima["shared"]:
            stats["token_gain"]+=1
        if minima["shared"]<=0<minima["F4"]:
            stats["shared_factor_gain"]+=1
        if not base and minima["F4"]<minima["actual"]:
            stats["D_gap"]+=1
        if not base and minima["F4"]<=0<minima["actual"]:
            stats["D_gain"]+=1
        details={}
        for method in ("F3","F4") + (() if base else ("actual",)):
            info=min(ds,key=lambda item:item[method])
            details[method]=dict(rival=info["rival"],
                values80={k:(v<<80)//self.unit for k,v in info.items() if type(v)==int and k!="rival"},
                paths=[info["sig_path"],info["err_path"],info["joint_path"]])
        return dict(depth=depth,base=base,population=pop,
                    positive={key:value>0 for key,value in minima.items()},
                    bounds80={key:(v<<80)//self.unit for key,v in minima.items()},
                    critical=details)


def study(job):
    panel,seed=job
    folder=ROOT/panel/str(seed)
    w,sha=load(panel,seed,folder)
    raw=(folder/"signal.json.gz").read_bytes()
    manifest=read(folder/"complete.json")
    require(sha256(raw).hexdigest()==manifest["files"]["signal.json.gz"],"ledger digest")
    info=json.loads(gzip.decompress(raw))
    require(info["policy"]=="signal" and info["seed"]==seed and
            info["model_sha256"]==sha256(wire(w)).hexdigest(),"model digest")
    fp.exp_neg.cache_clear()
    model=Gaps(w)
    stats=Counter()
    methods={"F3":set(),"shared":set(),"F4":set(),"actual":set(),"projected":set()}
    checked=[]
    for i,row in enumerate(info["records"]):
        item=model.audit(row,stats)
        if item is not None:
            checked.append(dict(index=i,**item))
        if item is None and not row[3]:
            continue
        # The identity set is consulted only for de-duplication after the
        # weight-based gate and each bound have already been determined.
        ids={cid(x) for x in product(*row[2])}
        require(len(ids)==row[5],"group cardinality")
        for key in ("F3","shared","F4"):
            if item is None or item["positive"][key]:
                methods[key].update(ids)
        if row[3]:
            methods["projected"].update(ids)
        if row[3] or item["positive"]["actual"]:
            methods["actual"].update(ids)
    require(methods["F3"]<=methods["shared"]<=methods["F4"]<=methods["actual"]
            and methods["projected"]<=methods["F4"],"inclusion")
    report=read(folder/"assessment.json")["policies"]["signal"]["levels"][4]
    require(report["base_added"]==len(methods["projected"]),"posterior F4 mismatch")
    failed=(folder/"fail.npy")
    require(sha256(failed.read_bytes()).hexdigest()==manifest["files"]["fail.npy"],"F0 digest")
    require(not methods["actual"].intersection(np.load(failed,allow_pickle=False).tolist()),"error accepted")
    stats["nodes"]=len(info["records"])
    stats.update({m+"_net":len(s) for m,s in methods.items()})
    stats.update(token_net=len(methods["shared"]-methods["F3"]),
                 shared_factor_net=len(methods["F4"]-methods["shared"]),
                 D_net=len(methods["actual"]-methods["F4"]))
    return dict(cohort=panel,seed=seed,weight_sha256=sha,signal_sha256=manifest["files"]["signal.json.gz"],
                max_den_shift44=model.change,max_error44=model.loss,
                summary=dict(stats),log=checked)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2,choices=(1,2))
    p.add_argument("--output",type=Path,default=RESULTS/"gaps.json.gz")
    p.add_argument("--development",action="store_true")
    args=p.parse_args()
    require(not args.output.exists(),"output already exists")
    plan=frozen()
    jobs=[(panel,s) for panel in ("official","prospective") for s in plan[panel]
          if not args.development or s in plan["development"]]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,row in enumerate(pool.map(study,jobs),1):
            rows.append(row)
            if i%20==0:
                print(i,flush=True)
    summary={}
    for tag in ("official","prospective","all"):
        total=Counter()
        for row in rows:
            if tag=="all" or tag==row["cohort"]:
                total.update(row["summary"])
        summary[tag]=dict(total)
    doc=dict(scope="Historical 3E signal residual tree only. Same nodes, no re-routing.",
             source=sha256(Path(__file__).read_bytes()).hexdigest(),
             summary=summary,models=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("xb") as f:
        f.write(gzip.compress(json.dumps(doc,separators=(",",":")).encode("ascii"),mtime=0))
    print(summary)


if __name__=="__main__":
    main()
