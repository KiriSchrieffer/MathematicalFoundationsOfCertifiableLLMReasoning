"""Post-hoc representation and directional inclusion checks, not a timing run."""
import argparse
from hashlib import sha256
from itertools import product
from math import prod
from time import perf_counter

import numpy as np
import psutil

from . import model, run, audit
from ..fast import engine, packet
from ..pipeline import require


def raw_state(task,lib,job):
    ok,measured,_,_=audit.post_inputs(job)
    w,source=model.loader(task)
    v,d=task["v"],task["d"]
    t=engine.prepare(lib,w)
    header=packet.meta(t,source)
    require(header==measured["measured"]["header"],"input binding")
    records,key=packet.read_file(run.OUT/task["label"]/"timed.gz",header)
    require(key==measured["measured"]["identity"],"proof digest")
    replay=packet.replay(t,records)
    stat=measured["measured"]["produced"]
    # Code 0 is the implicit F4-positive complement. Code 255 is the band
    # (regardless of the later terminal outcome). Codes 1..64 are j+1.
    state=np.zeros(v**4,np.uint8)
    for q,(matrix,labels) in enumerate(records):
        for raw in matrix.tolist():
            tag=255 if raw[3] else (raw[0]>>32)
            require(tag==255 or 1<=tag<=v,"wrong direction")
            axes=packet.axes(raw,4,q)
            members=np.fromiter((audit.encode(x,v) for x in product(*axes)),np.uint32,
                                count=prod(map(len,axes)))
            require(len(members)>0 and not state[members].any(),"invalid membership")
            state[members]=tag
    require(int(np.count_nonzero(state==255))==stat["band"]==replay["band"] and
            int(np.count_nonzero((state>0)&(state<=64)))==stat["reverse"]==replay["reverse"],
            "wrong proof outcomes")
    scores=t.t.scores.astype(object)<<(149-t.t.p)
    return t.t.parts[:5],scores,state.reshape((v,)*4),stat


def verify_seed(lib,task_for):
    old,score,base,stat=raw_state(*task_for(64,32,lib))
    tall,full,large,other=raw_state(*task_for(64,128,lib))
    require(np.array_equal(score,full) and all(np.array_equal(old[i],tall[i]) for i in (0,1,4)),
            "width changed scores or signals")
    require(all(np.all(old[i]<=tall[i]) for i in (2,3)),"narrower width loss grew")
    def negative(x):
        return (x>0)&(x<255)
    require(not np.any((large==0)&(base!=0)) and not np.any(negative(large)&~negative(base)) and
            not np.any((base==255)&(large!=255)), "width broke pointwise inclusion")
    require(other["all_rival_inputs"]<=stat["all_rival_inputs"] and
            other["active_total"]>=stat["active_total"] and other["slices"]>=stat["slices"],"width gate")
    width=dict(domain=64**4,old_band=stat["band"],new_band=other["band"],
               lost_forward=int(np.count_nonzero((base==0)&(large==255))),
               lost_reverse=int(np.count_nonzero(negative(base)&(large==255))),
               old_active=stat["active_total"],new_active=other["active_total"],
               old_gate=stat["all_rival_inputs"],new_gate=other["all_rival_inputs"],
               strict_C=int(np.count_nonzero(tall[2]>old[2])),
               strict_E=int(np.count_nonzero(tall[3]>old[3])))
    require(width["old_band"]+width["lost_forward"]+width["lost_reverse"]==width["new_band"],
            "incomplete transfer")
    del tall,large
    vocab={}
    for v in (48,32,16):
        less,scores,short,now=raw_state(*task_for(v,32,lib))
        sub=base[(slice(v),)*4]
        # Every surviving token, score, class and value has the same front.
        require(np.array_equal(scores,score[:v,:,:v]) and
                np.array_equal(less[0],old[0][:v,:v,:v]) and
                np.array_equal(less[1],old[1][:v,:,:v,:v]) and
                np.all(less[2]<=old[2][:v,:v,:v]) and
                np.array_equal(less[3],old[3][:v,:,:v,:v]) and
                np.array_equal(less[4],old[4]),"unexpected retained projection")
        require(not np.any((sub==0)&(short!=0)),"truncation lost a forward certificate")
        retained_witness=(sub>0)&(sub<=v)
        require(not np.any(retained_witness&~negative(short)),"retained negative witness lost")
        vocab[str(v)]=dict(domain=v**4,
                old_core_positive=int(np.count_nonzero(sub==0)),
                new_core_positive=int(np.count_nonzero(short==0)),
                old_core_negative=int(np.count_nonzero(negative(sub))),
                retained_negative_witnesses=int(np.count_nonzero(retained_witness)),
                new_core_negative=int(np.count_nonzero(negative(short))),
                old_band=int(np.count_nonzero(sub==255)),new_band=now["band"],
                less_C=int(np.count_nonzero(less[2]<old[2][:v,:v,:v])))
        old,score,base=less,scores,short
    return dict(width=width,vocab=vocab)


def test():
    import json
    done=json.loads((run.OUT/"complete.json").read_bytes())
    planned=json.loads(audit.bound(run.OUT/"plan.json",done["plan"]))
    require(planned==run.design(),"source drift")
    tasks={(task["seed"],task["v"],task["d"]):(task,job)
           for task,job in zip(planned["jobs"],done["jobs"],strict=True)}
    rows=[]
    with engine.build(columns=True,gate=True,standalone=True) as lib:
        for seed,_ in model.roster():
            def task_for(v,d,lib):
                task,job=tasks[seed,v,d]
                return task,lib,job
            r=verify_seed(lib,task_for)
            rows.append(dict(seed=seed,**r))
            print(seed,r["width"],flush=True)
    return dict(scope="post-hoc direction containment and full packet populations",
                source=run.digest(__file__),primary=run.digest(run.OUT/"complete.json"),records=rows)


if __name__=="__main__":
    import json
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    psutil.Process().cpu_affinity([22])
    result=test()
    file=run.OUT/"containment.json"
    if args.write:
        run.write(file,result)
    require(json.loads(file.read_bytes())==result,"post-hoc drift")
