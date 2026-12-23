"""Regression examples for assumptions in G1/G2 and the overlay verifier."""
from collections import Counter
from copy import deepcopy
from .adversarial import inspect,require,scalar,table,H,T,L
from .. import solver,check


def cases():
    stats=Counter()
    details={}

    def paired(specs,depth=1,policy="middle",model=1,wide=False):
        roots,f,s=table(specs,wide=wide)
        return inspect(roots,f,s,H(model),policy,depth,stats)

    a=paired([scalar([2,2,-1])])
    x=(0,0,0,63)
    require(a["vanilla"][0][0][x]==(1,1,1) and a["terminal"][0][0][x]==(1,1,2),
            "singleton recoded")
    details["single_to_multi"]=[a[v][-1]["profile"][0] for v in ("vanilla","terminal")]

    a=paired([scalar([0]*4,[2,-1])])
    options=[a[tag][-1]["costs"]["options"] for tag in ("vanilla","terminal")]
    require(options[1]>options[0],"axis-list charge can increase")
    details["option_charge"]=options

    a=paired([scalar([-1,-1]),scalar([-1,-1,1,1])])
    first=[a[tag][3][1] for tag in ("vanilla","prune")]
    require(first[1][0]>first[0][0] and first[1][1]>first[0][1],"cost tradeoff")
    require(len(a["vanilla"][1])==len(a["prune"][1]),"same full H obligations")
    details["prefix_H_and_members"]=first
    # A hypothetical nonlocal H accepts only after four earlier ledger rows.
    # The single eligible obligation is then accepted in vanilla, lost in
    # prune. This is why an arbitrary local eligibility test is insufficient
    # without a consistent decision on the same unchanged cell.
    start,g,h=table([scalar([-1,-1]),scalar([-1,-1,1,1])])
    times=[]
    for tag in ("vanilla","prune"):
        data,_,_=solver.grow(start,g,h,H(1),"middle",tag,1)
        require(len(data["proofs"])==1,"one call")
        times.append(data["proofs"][0][0])
    require(times[1]<4<=times[0],"history sensitivity")
    details["nonlocal_H_indices"]=times

    a=paired([scalar([0,0])],model=2)
    require(all(v[0][1] and all(row[0:2]==(0,0) for row in v[0][1].values())
                for v in a.values()),"parent inheritance")
    details["unrecoverable_without_parent"]=len(a["vanilla"][0][1])

    # No whole axis fiber is eligible. The single upper-right point at
    # the EXACT threshold still succeeds via local H after two cuts.
    a=paired([scalar([-1,0],[0,-1])],depth=2)
    require(len(a["prune"][0][1])==1 and a["prune"][1][0][1]==2,"U-empty false pruning")
    details["empty_U_but_surviving_point"]=list(a["prune"][0][1])

    # Weak prior child (gate exactly L with a failure of the F4 threshold)
    # may already have a positive H covering x=0, which a blind G-only cut
    # loses. Preserving it is mandatory, even when another G tile exists.
    a=paired([scalar([0,2,-1])])
    require(a["terminal"][0][1]==a["vanilla"][0][1] and
            x in a["terminal"][0][1] and not a["terminal"][0][0],"ambiguous fallback")
    details["ambiguous_old_H_saved"]=list(a["terminal"][0][1])

    # All G empty: no valid nonempty positive first child. Keep the original
    # pair in terminal mode. G2 can retire all future opportunities.
    a=paired([scalar([-1,-1,-1])])
    require(len(a["vanilla"][3])==len(a["terminal"][3])==2 and len(a["prune"][3])==1,
            "no legal replacement")
    details["empty_G_split_counts"]=[len(a[tag][3])-1 for tag in ("vanilla","terminal","prune")]

    # Large integer values including opposite signs, exact tie at gates.
    b=(1<<59)-1
    paired([scalar([b,b-1,-b],[-b+T,-b+L+(-L),b])],wide=True)
    paired([scalar([-b,b],[b,b-1])],wide=True,policy="signal")
    paired([scalar([T,L,L-1,T-1])],wide=True)
    details["semantic_thresholds"]=[T,L]
    return dict(tests=dict(stats),cases=details)


def attacks():
    counter=Counter()
    def reject(name,call):
        try:
            call()
        except (ArithmeticError,ValueError,TypeError,IndexError,KeyError):
            counter[name]+=1
            return
        raise ArithmeticError("unexpected acceptance: "+name)
    start,g,h=table([scalar([2,2,-1])])
    obj=H(1)
    rows,trace,_=solver.grow(start,g,h,obj,"middle","terminal",1)
    require(trace==[[0,"rescue",0,[0,1]]],"unexpected trace")
    def run(a=rows,t=trace,mode="terminal",policy="middle",n=1):
        check.verify(start,g,h,obj,policy,mode,a,t,limit=n)
    run()
    for field in range(8):
        change=deepcopy(rows)
        rec=change["records"][1]
        if field==2:rec[field][0].reverse()
        else:rec[field]+=1
        reject("changed_record",lambda:run(a=change))
    for key in (-1,False,0.,5):
        t=deepcopy(trace)
        t[0][0]=key
        reject("spurious_action_index",lambda:run(t=t))
    for field,replacement in ((1,"retire"),(1,"finish"),(1,"fake"),(2,True),(3,[0,0]),
                              (3,[False,1]),(3,[0,2]),(3,[0,1,2]),(3,[])):
        t=deepcopy(trace)
        t[0][field]=replacement
        reject("mutated_action",lambda:run(t=t))
    reject("duplicate_action",lambda:run(t=trace*2))
    reject("dropped_action",lambda:run(t=[]))
    reject("disallowed_version",lambda:run(mode="vanilla"))
    reject("bad_configuration",lambda:run(mode="undefined"))
    reject("bad_configuration",lambda:run(policy="undefined"))
    reject("bad_configuration",lambda:run(n=True))
    reject("bad_configuration",lambda:run(n=-1))
    reject("extra_field",lambda:run(a=dict(rows,custom=False)))
    for bad in ([],[True],[0,0],[0,1,2],[-1,2],[3]):
        reject("invalid_proposal",lambda:list(solver.cut(start[0],0,bad)))
    # Strict distinction: a no-op ledger is a valid dominance certificate,
    # but must not be reported as an exact run of the named greedy version.
    plain,none,_=solver.grow(start,g,h,obj,"middle","vanilla",1)
    run(a=plain,t=none)
    require((plain,none)!=(rows,trace),"expected noncanonical no-op")

    start,g,h=table([scalar([0,2,-1])])
    rows,trace,_=solver.grow(start,g,h,obj,"middle","terminal",1)
    for idx in (-1,True,1.0):
        tampered=deepcopy(rows)
        tampered["proofs"][0][0]=idx
        reject("bad_H_index",lambda:run(a=tampered,t=trace))
    tampered=deepcopy(rows)
    tampered["proofs"][0][1][0]["weighted"]+=1
    reject("bad_H_weight",lambda:run(a=tampered,t=trace))
    reject("missing_H",lambda:run(a=dict(rows,proofs=[]),t=trace))
    reject("duplicate_H",lambda:run(a=dict(rows,proofs=rows["proofs"]*2),t=trace))
    reject("false_early_stop",lambda:run(a=dict(rows,records=rows["records"][:1],proofs=[]),
                                       t=[[0,"retire"]],mode="prune"))
    return dict(rejected=dict(counter),total=sum(counter.values()),
                valid_noncanonical_fallback="accepted by structural check, distinguished by exact rerun")
