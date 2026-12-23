"""Extra cost scenarios and fault tests. Pure analysis of already measured clocks."""
from copy import deepcopy
from fractions import Fraction as F
from statistics import median
from verify_timers import *


def min_reuse(diff,init):
    if diff<=0:return None
    return max(1,(F(init)//F(diff))+1)


def scenario(view):
    # Number of identical uses needed to amortize an installation. These are arithmetic
    # stress scenarios, not additional elapsed-time observations.
    d=Counter()
    threshold=Counter()
    gate=[]
    for z in view:
        p,s=F(float(z["proof"])),F(float(z["scan"]))
        cp,cs=F(float(z["build_proof"])),F(float(z["build_scan"]))
        check(p<s and p+cp<s+cs,"warm or rebilled threshold changed")
        d[min_reuse(s-p,cp-cs)]+=1
        threshold[min_reuse(s-p,cp)]+=1
        gate.append(float((p+cp)/s))
    return dict(symmetric=dict(d),proof_installation_only=dict(threshold),
                first_use_proof_only_median=median(gate))


def faults():
    base=DATA/"timing"/"5-64"/"62001"
    truth=DATA/"proof"/"5-64"/"62001"
    r=load(base/"result0.json")
    hdr=r["proof"]["header"]
    raw=gzip.decompress(read(base/"repeat0.gz"))
    ids,ties=member_ids(truth,5,load(truth/"audit.json"))
    check(len(ties)>0,"must test the tie path")
    prior=load(base/"attempt.json")
    build=load(DATA/"timing"/("binary_"+prior["stamp"])/"build.json")
    # Every candidate is held in memory. All source bytes remain untouched.
    def mutate(a,j):
        return a[:j]+bytes([a[j]^1])+a[j+1:]
    cases={}
    def rejected(name,fn):
        try:fn()
        except ValueError as exc:cases[name]=str(exc)
        else:raise AssertionError("corruption accepted: "+name)
    rejected("truncated",lambda:unpack(raw[:-1],hdr,ids,ties))
    rejected("extra",lambda:unpack(raw+b"x",hdr,ids,ties))
    rejected("header",lambda:unpack(mutate(raw,7),hdr,ids,ties))
    rejected("target_tie_omitted",lambda:unpack(raw,hdr,ids,[]))
    wrong=ids.copy()
    wrong[-1]^=1
    rejected("same_size_wrong_id",lambda:unpack(raw,hdr,wrong,ties))
    pos=4+int.from_bytes(raw[:4],"little")
    for q in range(64):
        rows,labels=struct.unpack_from("<II",raw,pos)
        if rows:
            changed=bytearray(raw)
            struct.pack_into("<Q",changed,pos+16,0)
            rejected("empty_rectangle",lambda:unpack(bytes(changed),hdr,ids,ties))
            break
        pos+=8+32*rows+2*labels
    for k in ("archive","materialize","clear_rebuild","replay","build_separate"):
        edited=deepcopy(r)
        edited["proof"]["seconds"][k]=0.
        rejected("lost_"+k,lambda:pair_clocks(edited,build))
    altered=deepcopy(r)
    altered["scan"]["timing"]["compact"]=0.
    rejected("lost_scan_output",lambda:pair_clocks(altered,build))
    check(len(cases)==12,"negative controls")
    return cases


def main():
    pin()
    meta=load(HERE/"bindings.json")
    data=table(HERE/"pairs.csv",meta["pair_rows"])
    models=table(HERE/"models.csv",meta["model_rows"])
    for ref in models:
        check(float(ref["window"])<=1800 and int(ref["batch_peak"])<=4*2**30,"limits")
    code={}
    reuse={}
    for shape in SUITES:
        subset=[w for w in data if w["shape"]==shape]
        if not subset:continue
        mrows=[w for w in models if w["shape"]==shape]
        gaps=[abs(float(r["ratio"])-float(r["proof"])/float(r["scan"])) for r in mrows]
        applied=scenario(subset)
        by_model=Counter()
        for r in mrows:
            x=[w for w in subset if w["seed"]==r["seed"]]
            counts=[min_reuse(F(float(v["scan"]))-F(float(v["proof"])),F(float(v["build_proof"]))) for v in x]
            by_model[int(median(counts))]+=1
        code[shape]=dict(raw_repeats=applied,proof_only_model_reuse=by_model,
              ratio_of_medians_changes=sum(g>1.e-10 for g in gaps),max_aggregation_difference=max(gaps))
        reuse[shape]={}
        for n in (1,2):
            values=[]
            for m in mrows:
                measured=[(float(t["proof"])+float(t["build_proof"])/n)/float(t["scan"])
                          for t in subset if t["seed"]==m["seed"]]
                values.append(median(measured))
            reuse[shape][str(n)]=dict(minimum=min(values),median=median(values),maximum=max(values),
                                      models=len(values),below_one=sum(x<1 for x in values))
    memory=[int(r["batch_peak"]) for r in models]
    result=dict(alternate_costs=code,negative_checks=faults(),largest_peak=max(memory),
                cumulative_peak_nondecreasing=all(a<=b for a,b in zip(memory,memory[1:])),
                max_window=max(float(x["window"]) for x in models))
    save(HERE/"boundaries.json",(json.dumps(result,indent=2,sort_keys=True)+"\n").encode("ascii"))
    save(HERE/"model_fees.json",(json.dumps(reuse,indent=2,sort_keys=True)+"\n").encode("ascii"))
    print(result["alternate_costs"],len(result["negative_checks"]))


if __name__=="__main__":main()
