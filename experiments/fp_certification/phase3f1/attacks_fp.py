"""Counterfactual mutations of S1 on the actual unresolved cases. No training."""
from .base import OUT,receipt,need
from .machine import weights,machine,Front,np
from .residuals import gridline
from .s1 import Exact
from .point_truth import exp_minus,round_unit,mat,plus,ONE
from collections import Counter
import sys,json


def score(logits,m):
    rival=max((i for i in range(len(logits)) if i!=m),key=logits.__getitem__)
    return (logits[m]>logits[rival])-(logits[m]<logits[rival])


def output(seq,pivot,w,vals,r,O,U):
    denom=0
    coefficients=[]
    for i,t in enumerate(seq):
        v=exp_minus(round_unit(pivot-w[i][t]))
        coefficients.append(v)
        denom=round_unit(denom+v)
    if not denom:return None
    z=mat([round_unit(t*ONE,denom) for t in coefficients],[vals[i][t] for i,t in enumerate(seq)])
    return mat(plus(r,mat(z,O)),U)


def run(save):
    cases=json.loads((OUT/"residuals.json").read_bytes())["roots"]
    metrics=Counter()
    samples={}
    last=None
    with machine() as lib:
        for item in cases:
            if not item["open"]:continue
            seed,q,m,n=item["key"]
            if seed!=last:
                W=weights("4-64" if seed<=61096 else "5-64",seed)
                last=seed
                O=list(map(gridline,W["O"]))
                U=list(map(gridline,W["U"]))
            f=Front(lib,W,q)
            ledger=Exact(f).prices(m)
            w=list(map(gridline,f.s))
            v=[list(map(gridline,x)) for x in f.V]
            r=gridline(f.r)
            global_c=max([w[-1][q]]+[max(t[:m+1]) for t in w[:-1]])
            for _,x,contest,t,_ in item["open"]:
                metrics["tested"]+=1
                sums=ledger[np.arange(len(x)),x].sum(axis=0)
                bad_j=min((j for j in range(64) if j!=m),key=lambda j:sums[0,j])
                genuine=int(sums[1,bad_j])
                lower=int(sums[0,bad_j])
                actual=max(w[i][tok] for i,tok in enumerate(x))
                y=output(x,actual,w,v,r,O,U)
                need(y is not None and score(y,m)==t and lower<16 and genuine<16,"known point")
                if t>0 and -lower>=16:
                    metrics["negating_forward_gives_false_exclusion"]+=1
                    samples.setdefault("negated",dict(key=item["key"],x=x,j=bad_j,
                            forward_lower_ticks=lower,reverse_lower_ticks=genuine,
                            observed_positive_gap=(y[m]-y[bad_j])/ONE))
                if t<0 and -max(int(a) for j,a in enumerate(sums[1]) if j!=m)>=16:
                    metrics["negating_reverse_gives_false_acceptance"]+=1
                    samples.setdefault("reverse_negated",dict(key=item["key"],x=x,j=contest,
                            observed_negative_gap=(y[m]-y[contest])/ONE))
                if global_c==actual:continue
                metrics["actual_peak_below_c"]+=1
                z=output(x,global_c,w,v,r,O,U)
                if z is None:metrics["changed_denominator_zero"]+=1
                else:
                    if y!=z:metrics["changed_logits"]+=1
                    if score(z,m)!=t:
                        metrics["changed_classification"]+=1
                        samples.setdefault("modified_graph",dict(key=item["key"],x=x,
                            score_gap=(global_c-actual)/ONE,actual=t,modified=score(z,m)))
    # q=m=1, n=0, K=2, d=1. E_0=16, E_1=1, Q=K=4, P=0.
    # Both scores on (1,1) are 16. A possible prefix 0 gives c=256.
    need(exp_minus((256-16)*ONE)==0 and exp_minus(0)==ONE,"underflow trap")
    # Check the shift disguising the reversed sum on both sides of the cutoff.
    need(all(((31-v)>=16)==(v<=15) for v in range(-200,201)) and (32-16)>=16 and 30-15<16,"strict")
    data=dict(summary=dict(metrics),samples=samples,synthetic_shift=dict(real_peak=16,alternative=256,
          true_denominator=2,modified_denominator=0))
    receipt("attacks_fp.json",data,save)
    print(data)


if __name__=="__main__":run("--save" in sys.argv)
