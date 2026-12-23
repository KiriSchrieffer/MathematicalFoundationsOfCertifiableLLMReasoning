"""Post hoc, exact terminal and per-input audit from Phase 3E archives.

Everything written by this file is diagnostic and outcome-selected. It cannot
serve as an unbiased benchmark or contribute to held-out coverage numbers.
"""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import argparse
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from itertools import groupby, product
from math import prod
from pathlib import Path
import csv, gzip, json, sys

from ... import preflight
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require, dot
from ...phase3d.near import Exact
from ...phase3d2 import half
from ...phase3d2.cells import BITS, THRESHOLD, GATE
from .frozen import Frozen, HERE, cases, sha, wire, identifier, decode, ANCHOR, MISSED
from .prefix import readout
from .ferrers import depth_support

I=fp.ONE
Q=1<<BITS
R32=1<<40
R80=1<<80
POLICY="signal"


def margin(logits,target):
    rival=max((j for j in range(len(logits)) if j!=target),key=logits.__getitem__)
    return rival,F(logits[target]-logits[rival],I)


def mullo(x,h):
    return (x*h)>>BITS


def ticks(value,unity):
    return (R80*value)//unity


def differences(w, model, x, true_out, j):
    """Signed exact error at each operation family, in a common rational scale."""
    m=max(x)
    q=x[-1]
    u=model.k.columns
    delta=[a-b for a,b in zip(u[m],u[j],strict=True)]
    proj=[dot(row,delta) for row in w["O"]]
    r=model.k.r[q]
    s=[model.k.scores[q][i][t] for i,t in enumerate(x)]
    h=[fp.exp_neg(fp.rn(a-max(s))) for a in s]
    D=preflight.total(h)
    V=[model.vo[i][t] for i,t in enumerate(x)]
    ph=[fp.rn(t*I,D) for t in h]
    prods=[[fp.rn(t*a,I) for a in row] for t,row in zip(ph,V,strict=True)]
    z=fp.linear(ph,V)
    o=fp.linear(z,w["O"])
    y=fp.add(r,o)
    Fouts=fp.linear(y,w["U"])
    require(Fouts==true_out,"decomposition trace")
    unit=D*I**4
    center=dot(r,delta)*I**2*D+sum(t*dot(v,proj)*I for t,v in zip(h,V,strict=True))
    # Signed contribution of the actual minus the unrounded analysis center.
    terms={}
    terms["divide"]=sum((p*D-t*I)*dot(v,proj) for p,t,v in zip(ph,h,V,strict=True))
    terms["value_products"]=D*sum(I*dot(zp,proj)-p*dot(v,proj)
            for zp,p,v in zip(prods,ph,V,strict=True))
    terms["value_adds"]=D*I*(dot(z,proj)-sum(dot(zp,proj) for zp in prods))
    terms["output_projection"]=D*I*(I*dot(o,delta)-dot(z,proj))
    terms["residual"]=D*I**2*(dot(y,delta)-dot(o,delta)-dot(r,delta))
    terms["readout_m"]=D*I**2*(I*true_out[m]-dot(y,u[m]))
    terms["readout_j"]=-D*I**2*(I*true_out[j]-dot(y,u[j]))
    require(center+sum(terms.values())==(true_out[m]-true_out[j])*D*I**3,"signed telescope")
    ideal_sum=sum(h)
    den_shift=F(sum(t*dot(v,proj) for t,v in zip(h,V,strict=True)),I**3)*(
              F(1,D)-F(1,ideal_sum))
    return dict(rival=j,center=str(F(center,unit)),signed={k:str(F(v,unit)) for k,v in terms.items()},
                denominator_relative_to_exact_h_sum=str(den_shift),
                largest_signed_magnitude=max(terms,key=lambda k:abs(terms[k])))


class Evidence:
    def __init__(self,source):
        self.source=source
        self.w=source.w
        self.e=Exact(source.w)
        self.h=half.Bound(source.w)
        require(self.e.k.scores==self.h.s and self.e.k.r==self.h.r and self.e.vo==self.h.v,
                "front end disagreement")
        self.scale=self.e.k.coeff[0]*I**2
        self.unit=self.e.unit
        self.edge=lru_cache(maxsize=8192)(self._edge)

    def _edge(self,q,m,M,i,t):
        """Reproduce the directed 44-bit old score and score-only gate."""
        k=self.e.k
        pre=preflight.exp_negative(preflight.rn(k.scores[q][i][t]-M))
        h=fp.exp_neg(fp.rn(k.scores[q][i][t]-M))
        require(pre==h,"integer exponential disagreement")
        hpair=(h*Q//I,-((-h*Q)//I))
        lo,hi=k.ends[i]
        interval=(lo*Q>>k.shift,-((-hi*Q)>>k.shift))
        S=self.scale
        T=S<<k.shift
        result=[]
        for (a,C,_),(b,E) in zip(self.e.res(q,m),self.e.slot(i,t,m),strict=True):
            a0,b0=a*Q//S,b*Q//T
            a1,b1=a0+(-C*Q//S),b0+(-E*Q//T)
            def edge(v,y):
                v=mullo(v,interval[v<0])+y
                return mullo(v,hpair[v<0])
            result.append((edge(a1,b1),edge(a0,b0)))
        return result

    def aggregate(self,axes):
        q=axes[-1][0]
        m=max(map(max,axes))
        ss=[[self.h.s[q][i][t] for t in a] for i,a in enumerate(axes)]
        M=max(map(max,ss))
        require(max(map(min,ss))==M and max(map(min,axes))==m and len(axes[-1])==1,"variable pivot")
        first=next(i for i,s in enumerate(ss) if M in s)
        require(min(ss[first])==M,"first pivot changes")
        layer=[[self.edge(q,m,M,i,t) for t in a] for i,a in enumerate(axes)]
        def per_class(index,rival):
            at=[min((item[index][rival],t) for t,item in zip(a,choices,strict=True))
                for a,choices in zip(axes,layer,strict=True)]
            return sum(v for v,t in at),tuple(t for v,t in at)
        f4={j:per_class(j-(j>m),0) for j in range(64) if j!=m}
        gate={j:per_class(j-(j>m),1) for j in range(64) if j!=m}
        return f4,gate,first,M

    def cell_score(self,axes, reference=None, archived=None):
        """Evaluate frozen F4 and H. No truth lookup is performed in this method."""
        f,g,pivot,M=self.aggregate(axes)
        j=min(f,key=lambda j:f[j][0])
        jg=min(g,key=lambda j:g[j][0])
        wf,wg=f[j][0],g[jg][0]
        bad=[i for i,(c,x) in f.items() if c<THRESHOLD]
        team=None
        if bad and wg>=GATE:
            team=self.h.prove(axes,bad)
        blocked=[] if not team else [x["rival"] for x in team if x["weighted"]<=0]
        ok=(not bad) or (team is not None and not blocked)
        if reference is not None:
            require(reference[-2:]==[wf,wg] and reference[3]==int(not bad) and reference[4]==int(ok),
                    "stored 44-bit group bound or verdict differs")
            require(team==archived,"half evidence differs")
        return dict(size=prod(map(len,axes)), first_max=pivot, max_score=str(F(M,I)), f4_rival=j,
                    f4_minimizer=identifier(f[j][1]), f4_ticks44=wf, gate_ticks44=wg,
                    gate_rival=jg, gate_minimizer=identifier(g[jg][1]), unresolved_f4=bad,
                    half_trigger=bool(team), unresolved_half=blocked, old_ok=ok, half=team)

    def diagnose_prefix(self,axes,verdict):
        """Subsample-independent checks on the unverified directions only."""
        info=self.h.envelope(axes)
        Y=info["y"]
        m=info["m"]
        def bound(j,p):
            return readout(Y,self.h.U[m],self.h.U[j],p)
        rivals=verdict["unresolved_half"] if verdict["half_trigger"] else verdict["unresolved_f4"]
        curves={}
        for j in rivals:
            curve=[bound(j,p)[0] for p in range(32)]
            first=next((i for i,n in enumerate(curve) if n>0),None)
            curves[j]=dict(earliest=first, pass_at_zero=curve[0]>0,pass_at_31=curve[-1]>0,
                best_p=max(range(32),key=curve.__getitem__),
                lower_bounds=[str(F(c,I*I)) for c in curve])
        common=next((i for i in range(32) if all(F(row["lower_bounds"][i])>0 for row in curves.values())),
                    None) if curves else None
        return dict(curves=curves, common_earliest=common, y_nonconstant=sum(a!=b for a,b in Y),
                    policy_pass=all(row["pass_at_zero"] or row["pass_at_31"] for row in curves.values()))

    def profile(self,x):
        raw=self.e.evaluate(x)
        actual=fp.forward(self.w,x)
        require(actual==preflight.forward(self.w,x),"independent integer disagreement")
        m=max(x)
        for j,entry in raw["per_j"].items():
            require(actual[m]-actual[j]==entry[6],"wrong rival distance")
        real=preflight.real_margin(self.w,x)
        score=self.cell_score([[v] for v in x])
        require(0 <= (raw["F4"] << BITS)-score["f4_ticks44"]*self.unit <= 2112*self.unit,"point projection")
        pref=self.diagnose_prefix([[v] for v in x],score) if not score["old_ok"] else None
        exact=str(F(raw["gap"],I))
        row=dict(x=x,input_id=identifier(x),target=m,rival=raw["rival"],margin=exact,
            real_interval_1e_minus_12=real,D=str(F(raw["D"],I)),
            F3_floor80=ticks(raw["F3"],self.unit), F4_floor80=ticks(raw["F4"],self.unit),
            D_exact_floor80=ticks(raw["D_exact"],self.unit),
            F3_exact_sign=(raw["F3"]>0)-(raw["F3"]<0),
            F4_exact_sign=(raw["F4"]>0)-(raw["F4"]<0),
            D_exact_sign=(raw["D_exact"]>0)-(raw["D_exact"]<0),
            F4_exact_rival=raw["j4"], point=score, prefix=pref)
        if pref is not None:
            for j,r in pref["curves"].items():
                require(all(F(lb)*I<=actual[m]-actual[j] for lb in r["lower_bounds"]),
                        "prefix overstates actual rival margin")
        if raw["gap"]<=0:
            require(not score["old_ok"] and not pref["policy_pass"],"invalid singleton")
        return raw,actual,row



def dimensions(axes):
    return tuple(i for i,axis in enumerate(axes) if len(axis)>1)


def rect_key(axes):
    return tuple(map(tuple,axes))


def min_depth(cell, x, variant):
    """Offline number of arbitrary-subset axis cuts that could certify x."""
    from itertools import combinations
    axes=cell["axes"]
    for d in range(len(dimensions(axes))+1):
        for slots in combinations(dimensions(axes),d):
            B=rect_key([[x[i]] if i in slots else a for i,a in enumerate(axes)])
            if cell["proof"](B)[variant]:
                return list(slots)
    return None


def geometric(axes, x, blockers):
    """Truth-only oracle; largest pure rectangle containing x and per-axis cost."""
    from itertools import combinations
    reduced=dimensions(axes)
    hit=depth_support(x,blockers,axes)
    if not blockers:
        return hit,prod(map(len,axes))
    if len(reduced)==1:
        return hit,len(axes[reduced[0]])-len(blockers)
    require(len(reduced)==2,"more than two axes")
    a,b=sorted(reduced,key=lambda i:len(axes[i]))
    best=0
    # Selecting a row subset forces only its forbidden columns out of the rectangle.
    others=[t for t in axes[a] if t!=x[a]]
    for size in range(len(others)+1):
        for subset in combinations(others,size):
            forbid={t[b] for t in blockers if t[a]==x[a] or t[a] in subset}
            if x[b] not in forbid:
                best=max(best,(size+1)*(len(axes[b])-len(forbid)))
    return hit,best


def scalar_flags(verdict,prefix):
    return dict(F4=not bool(verdict["unresolved_f4"]), H=verdict["old_ok"],
                P0=verdict["old_ok"] or (bool(verdict["half_trigger"]) and
                   all(row["pass_at_zero"] for row in prefix["curves"].values())),
                P31=verdict["old_ok"] or (bool(verdict["half_trigger"]) and prefix["policy_pass"]))


def exact_group(proof,profiles,axes):
    """Enumerate all selected inputs and directions. Not used by the new rules."""
    m=max(map(max,axes))
    jlist=[j for j in range(64) if j!=m]
    def val(x,j,idx):
        return profiles[x][0]["per_j"][j][idx]
    def min_at(j,column):
        return min((val(x,j,column),x) for x in profiles)
    g={j:min_at(j,0) for j in jlist}
    e={j:max((val(x,j,1),x) for x in profiles) for j in jlist}
    s={j:g[j][0]-e[j][0] for j in jlist}
    joint={j:min_at(j,2) for j in jlist}
    real_den={j:min_at(j,3) for j in jlist}
    j3=min(jlist,key=lambda j:s[j])
    j4=min(jlist,key=lambda j:joint[j][0])
    jd=min(jlist,key=lambda j:real_den[j][0])
    for j in jlist:
        require(s[j]<=joint[j][0]<=real_den[j][0],"relaxation order")
    f=frozenset(profiles)
    require(f==frozenset(product(*axes)),"enumeration")
    unit=proof.e.unit
    selected=joint[j4][1]
    signal=val(selected,j4,4)
    loss=val(selected,j4,5)
    require(signal-loss==joint[j4][0],"bad joint witness")
    return dict(f3_j=j3,f3_floor80=ticks(s[j3],unit),
                f3_signal_arg=identifier(g[j3][1]),f3_loss_arg=identifier(e[j3][1]),
                f4_j=j4,f4_floor80=ticks(joint[j4][0],unit),f4_arg=identifier(selected),
                f4_signal_floor80=ticks(signal,unit),f4_loss_floor80=ticks(loss,unit),
                exact_D_j=jd,exact_D_floor80=ticks(real_den[jd][0],unit),
                unresolved_exact_F4=[j for j in jlist if joint[j][0]<=0],
                per_rival_minima_sha256=sha(wire([(j,s[j],joint[j][0],real_den[j][0]) for j in jlist])),
                exact_unit_exponent=-(unit.bit_length()-1),exact_F3=s[j3],exact_F4=joint[j4][0],
                actual_D=real_den[jd][0])


def route(proof,axes):
    """Return a classifier over subsets with no F0 access in its decision path."""
    @lru_cache(maxsize=None)
    def predict(canonical):
        opts=[list(x) for x in canonical]
        state=proof.cell_score(opts)
        secondary=proof.diagnose_prefix(opts,state) if not state["old_ok"] and state["half_trigger"] else None
        if secondary is not None or state["old_ok"]:
            return scalar_flags(state,secondary)
        return dict.fromkeys(("F4","H","P0","P31"),False)
    return dict(axes=axes,proof=predict)


def signal_trial(proof,axes,max_depth=6):
    """Continue the frozen weakest-rival rule. Every verdict is computed before F0."""
    from ...phase3d2.cells import bisect
    q,m=axes[-1][0],max(map(max,axes))
    M=max(proof.h.s[q][i][t] for i,a in enumerate(axes) for t in a)
    edges=[]
    ids=[]
    for i,axis in enumerate(axes):
        options=[]
        for t in axis:
            options.append(len(edges))
            values=[x[0] for x in proof.edge(q,m,M,i,t)]
            values.insert(m,0)
            edges.append(values)
        ids.append(options)
    import numpy as np
    edge=np.asarray(edges,dtype=np.int64)
    pending=[(0,axes,ids,m)]
    trace=[]
    for d in range(max_depth+1):
        nxt=[]
        for cell in pending:
            opts=cell[1]
            s=proof.cell_score(opts)
            p=proof.diagnose_prefix(opts,s) if s["half_trigger"] and not s["old_ok"] else None
            flags=scalar_flags(s,p) if s["old_ok"] or p else dict.fromkeys(("F4","H","P0","P31"),False)
            trace.append(dict(extra_depth=d,axes=opts,verdict=flags,size=s["size"],f4=s["f4_ticks44"],
                gate=s["gate_ticks44"],rival=s["f4_rival"],prefix=p))
            if s["size"]>1 and not flags["F4"] and d<max_depth:
                f=proof.aggregate(opts)[0]
                coef=[f[i][0] if i!=m else 1<<62 for i in range(64)]
                nxt.extend(bisect(cell,np.asarray(coef,dtype=np.int64),edge,"signal"))
        pending=nxt
    return trace


def terminal(proof, index, expected, middle):
    source=proof.source
    old=source.signal[index]
    axes=old[2]
    number=old[0]
    require(index not in source.stop and not old[4],"not an unresolved terminal")
    path=[]
    for i in source.path(index):
        r=source.signal[i]
        require(r[0]==number and not r[4],"ancestor already accepted")
        score=proof.cell_score(r[2],r,source.proofs.get(i))
        path.append(dict(index=i,depth=r[1],axes=r[2],**score))
    state=path[-1]
    check=route(proof,axes)
    prefix=proof.diagnose_prefix(axes,state) if state["half_trigger"] else None
    trace=signal_trial(proof,axes)
    # Truth and full classification are consulted only after these diagnostics.
    profiles={x:proof.profile(x) for x in product(*axes)}
    negatives={x for x,(raw,logits,meta) in profiles.items() if raw["gap"]<=0}
    positives=sorted(set(profiles)-negatives)
    require(len(profiles)==old[5] and set(map(identifier,positives))==set(expected),"membership disagreement")
    require(all((x in negatives)==(identifier(x) in source.fail) for x in profiles),"F0 mismatch")
    for row in trace:
        for x in product(*row["axes"]):
            if any(row["verdict"].values()):
                require(x not in negatives,"additional diagnostic false acceptance")
    precision=exact_group(proof,profiles,axes)
    gap=(precision["exact_F4"]<<44)-state["f4_ticks44"]*proof.e.unit
    require(0<=gap<=2112*proof.e.unit,"group projection")
    require(state["f4_ticks44"]==min(row[2]["point"]["f4_ticks44"] for row in profiles.values()),
            "F4 restricted extremum")
    require(state["gate_ticks44"]==min(row[2]["point"]["gate_ticks44"] for row in profiles.values()),
            "gate restricted extremum")
    require(not any(profiles[x][2]["point"]["old_ok"] and x in negatives for x in profiles),"point failure")
    if not negatives:
        require(state["half_trigger"] and state["unresolved_half"],"unexpected gate block")
        require(prefix is not None,"missing prefix")
        for j,p in prefix["curves"].items():
            for value in p["lower_bounds"]:
                require(all(F(value)*I<=profiles[x][0]["per_j"][j][6] for x in profiles),
                        "cell prefix failed")
    if state["half_trigger"]:
        for claim in state["half"]:
            j=claim["rival"]
            for raw,_,_ in profiles.values():
                for term in ("uniform","coupled","ranged","weighted"):
                    require(claim[term]*I**2<=raw["per_j"][j][6]*raw["D"]*R32,"half overstates")
                require(claim["lower"]*I <= raw["per_j"][j][6]*R32,"half unweighted")
    cell_key=f"{source.cohort}/{source.seed}/{index}"
    out=[]
    for x in positives:
        raw,logits,meta=profiles[x]
        rec=expected[identifier(x)]
        require(meta["rival"]==rec["rival"] and meta["target"]==rec["target"] and
               F(meta["margin"])==F(rec["exact_margin"]) and int(bool(negatives))==rec["contains_failure"]
               and (meta["input_id"] in source.low)==bool(rec["low"]),
               "archived margin mismatch")
        require(tuple(rec[f"t{d}"] for d in range(4))==x and old[1]==rec["depth"] and old[5]==rec["size"]
                and old[6]==rec["F4_ticks44"] and old[7]==rec["gate_ticks44"],"archived terminal mismatch")
        support,area=geometric(axes,x,negatives)
        depths={key:min_depth(check,x,key) for key in ("F4","H","P0","P31")}
        trajectory={}
        for step in trace:
            if not all(v in a for v,a in zip(x,step["axes"],strict=True)):
                continue
            for method,ok in step["verdict"].items():
                if ok and method not in trajectory:
                    trajectory[method]=[step["extra_depth"],step["size"]]
        near=None
        if negatives:
            bad=min(negatives,key=lambda y:(sum(b!=a for a,b in zip(x,y)),profiles[y][0]["gap"],y))
            wrong=profiles[bad][2]
            near=dict(id=identifier(bad),x=bad,rival=wrong["rival"],margin=wrong["margin"],
                     different_axes=[i for i in range(4) if x[i]!=bad[i]])
        jvals=sorted({raw["rival"],raw["j4"],state["f4_rival"]})
        exact_trace=[differences(proof.w,proof.e,x,logits,j) for j in jvals]
        row=dict(cohort=source.cohort,seed=source.seed,input_id=identifier(x),cell=cell_key,
                 terminal_record=index,alternate_middle_terminal=middle.get(identifier(x)),
                 middle_accepted=identifier(x) not in middle,depth=old[1],root=number,
                 low=rec["low"],nearest_failure=near,min_cuts_truth=support,largest_truth_rectangle=area,
                 min_cuts_rule=depths,continued=trajectory,signed_errors=exact_trace,**{k:v for k,v in meta.items()
                  if k!="input_id"})
        out.append(row)
    g=dict(key=cell_key,root=source.roots[number],path=path,terminal=index,count=old[5],axes=axes,
           positives=[identifier(x) for x in positives],failures=[identifier(x) for x in sorted(negatives)],
           exact=precision,prefix=prefix,continuation=trace,
           member_evidence=[dict(id=identifier(x),x=x,rival=row["rival"],margin=row["margin"],
                                 F4_ticks44=row["point"]["f4_ticks44"],old=row["point"]["old_ok"],
                                 exact_F4_sign=row["F4_exact_sign"],real_interval=row["real_interval_1e_minus_12"])
                           for x,(_,_,row) in profiles.items()])
    check["proof"].cache_clear()
    return g,out


def model_job(job):
    (cohort,seed),records=job
    source=Frozen(cohort,seed)
    require(source.membership("signal")=={r["input_id"]:r["terminal_record"] for r in records},
            "missing or extra positive IDs")
    middle=source.membership("middle")
    proof=Evidence(source)
    expected=defaultdict(dict)
    for row in records:
        expected[row["terminal_record"]][row["input_id"]]=row
    groups=[]
    inputs=[]
    for j,rows in sorted(expected.items()):
        g,x=terminal(proof,j,rows,middle)
        groups.append(g)
        inputs.extend(x)
    proof.edge.cache_clear()
    proof.e.slot.cache_clear()
    proof.e.res.cache_clear()
    proof.e.k.alpha.cache_clear()
    proof.e.k.beta.cache_clear()
    proof.e.k.direction.cache_clear()
    print(cohort,seed,len(groups),len(inputs),flush=True)
    return dict(cohort=cohort,seed=seed,weights=source.weight,ledgers=source.wire,groups=groups,inputs=inputs)


def generate(records,workers):
    jobs=[(key,list(items)) for key,items in groupby(records,key=lambda r:(r["cohort"],r["seed"]))]
    if workers==1:
        return [model_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(model_job,jobs))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3,choices=range(1,5))
    parser.add_argument("--dest",type=Path,default=HERE/"results"/"diagnosis.json.gz")
    parser.add_argument("--seeds",type=int,nargs="+")
    args=parser.parse_args()
    if args.dest.exists():
        raise FileExistsError("choose a new output path")
    selection=cases()
    if args.seeds:
        selection=[r for r in selection if r["seed"] in args.seeds]
        require(selection and args.dest!=(HERE/"results"/"diagnosis.json.gz"),"separate audit subsets")
    data=generate(selection,args.workers)
    archive=dict(scope="post-selection only",release=ANCHOR,missed=MISSED,models=data)
    payload=wire(archive)
    args.dest.parent.mkdir(parents=True,exist_ok=True)
    with args.dest.open("xb") as fh:
        fh.write(gzip.compress(payload,compresslevel=6,mtime=0))
    print("models",len(data),"physical_sha256",sha(args.dest.read_bytes()),"logical_sha256",sha(payload))


if __name__=="__main__":
    main()
