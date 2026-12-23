"""Pre-F4 decision change forecast. No sequence or outcome enumeration.

forecast() takes only a frozen network and the accelerated library.
compare() invokes the projected F4 engine for comparison AFTER forecasting.
No ground truth or historical labels are read by either function.
"""
from collections import Counter
from ctypes import POINTER,c_void_p,c_int
from hashlib import sha256
from time import perf_counter

import numpy as np

from ...phase3c.checker import require
from ...phase3d import engine
from ...phase3d2 import rebuild
from ...phase3d2.experiment import wire
from .. import accelerated
from .gain_gate import SignalGate,decision,ERROR44,Q


def layout(w):
    mask=rebuild._mask(w)
    inside,refine=rebuild._partition(mask)
    existing={g[:3]:g[3] for g in inside}
    outside=[]
    full=[]
    for q in range(64):
        for m in range(q,64):
            for n in range(4-(q<m)):
                if m==0 and n:
                    continue
                key=q,m,n
                low=existing.get(key,[])
                full.append((*key,list(range(m)) if n else [],0,-1,-1))
                if (n and len(low)<m) or (not n and key not in existing):
                    outside.append((*key,low,int(n>0),-1,-1))
    return dict(inside=inside,out=outside,full=full,refine=refine),sha256(mask.tobytes()).hexdigest()


def _hash(data):
    return sha256(wire(data)).hexdigest()


def _times(**parts):
    return {k:round(v,6) for k,v in parts.items()}


def prepare(w,lib):
    array=np.ctypeslib.ndpointer(dtype=np.int64,ndim=2,flags="C_CONTIGUOUS")
    lib.measure.argtypes=[POINTER(c_void_p),array,c_int,c_int,array]
    lib.measure.restype=c_int
    sections,digest=layout(w)
    groups=[g for seq in sections.values() for g in seq]
    coeff,native=accelerated.local_tables(w,lib)
    ev=accelerated.Evaluator(lib,coeff,groups)
    # Discovery only. The frozen windows routine skips all solver calls here.
    all_windows=np.empty((len(groups),7),dtype=np.int64)
    all_windows[:,0]=np.arange(len(groups))
    all_windows[:,1:4]=0
    all_windows[:,4:]=63
    stats=ev.run(all_windows,discover=True)
    require(np.array_equal(stats[:,0],ev.expected),"discovery mismatch")
    ev.fill()
    return ev,sections,groups,digest,native


def forecast(w,lib):
    """Classify projected F3 and F4 signs using F3 and zero-loss F3 only.

    This returns an immutable prediction list plus state for optional auditing.
    Positive lower bounds are sound conditional results under the 3D arithmetic
    table contract. Unknown means a real F4 evaluation is still necessary.
    """
    start=perf_counter()
    ev,sections,groups,mask,native=prepare(w,lib)
    pack=ev.groups,ev.expected
    ready=perf_counter()
    F3=engine.measure(lib,ev.tables,pack,3)
    first=engine.minima(F3,pack)
    done3=perf_counter()
    preds=["both" if a>0 else "neither" for a in first]
    failed=np.flatnonzero(first<=0)
    if len(failed):
        subset=(np.ascontiguousarray(ev.groups[failed]),ev.expected[failed])
        signal=list(ev.tables)
        signal[5]=np.zeros_like(signal[5])
        signal[6]=np.zeros_like(signal[6])
        relaxed=engine.measure(lib,signal,subset,3)
        active=failed[engine.minima(relaxed,subset)>0].tolist()
    else:
        active=[]
    screened=perf_counter()
    records=[]
    if active:
        ctx=SignalGate(w)
        for index in active:
            branches=ctx.constrained(groups[index])
            require(len(branches)==int(F3[index,1]) and
                    sum(r[0].paths for n,r in branches.values())==ev.expected[index],"branch count")
            directions=[v for _,rows in branches.values() for v in rows]
            g=min(z.separate for z in directions)
            lower=min(z.joint_lo for z in directions)
            higher=min(z.joint_hi for z in directions)
            m=groups[index][1]
            projected=min(int(b) for j,b in enumerate(F3[index,2:]) if j!=m)
            require(0<=g*Q-projected*ctx.unit<=ERROR44*ctx.unit,"F3 lower")
            verdict=decision(directions,ctx.unit,True)
            require(verdict!="both","inconsistent positive")
            preds[index]=verdict
            records.append(dict(index=index,population=int(ev.expected[index]),
                branches=len(branches),active_edges=sum(e for e,r in branches.values()),
                options=groups[index],projected_F3=projected,forecast=verdict,
                exact_old=decision(directions,ctx.unit),
                ticks80=[(t<<80)//ctx.unit for t in (g,lower,higher)],point_value=lower==higher))
    done=perf_counter()
    info=dict(native=native,exp_pairs=int(np.count_nonzero(ev.ready)),mask=mask,
              weight=_hash(w),calls=len(groups),runs=len(failed),candidate_count=len(active),
              forecasts=records,pre_F4_digest=_hash(preds),
              times=_times(preparation=ready-start,F3=done3-ready,
                           zero_loss=screened-done3,gate=done-screened))
    return info,(ev,sections,F3,tuple(preds))


def compare(state):
    """Post-commit projected F4 audit of every previous prediction."""
    ev,sections,F3,preds=state
    start=perf_counter()
    pack=(ev.groups,ev.expected)
    F4=engine.measure(ev.lib,ev.tables,pack,4)
    one=engine.minima(F3,pack)>0
    four=engine.minima(F4,pack)>0
    require(np.all(~one|four),"F3 positive, F4 negative")
    output={}
    first=0
    for name,layout_rows in sections.items():
        stop=first+len(layout_rows)
        counts=Counter()
        positive=[]
        for index in range(first,stop):
            actual="both" if one[index] else ("joint_only" if four[index] else "neither")
            forecasted=preds[index]
            require(forecasted=="unresolved" or actual==forecasted,"false decision forecast")
            counts["total"]+=1
            counts[forecasted]+=1
            counts["actual_"+actual]+=1
            if actual=="joint_only":
                positive.append(index)
                counts["gain"]+=int(ev.expected[index])
        output["in" if name=="inside" else name]=dict(
            groups=_hash(layout_rows),F3=sha256(F3[first:stop].tobytes()).hexdigest(),
            F4=sha256(F4[first:stop].tobytes()).hexdigest(),
            counts=dict(counts),hits=positive)
        first=stop
    require(first==len(preds),"partition mismatch")
    return output,perf_counter()-start
