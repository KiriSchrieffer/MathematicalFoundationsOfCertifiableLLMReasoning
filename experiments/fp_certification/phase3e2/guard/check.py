"""Structural replay from trusted projection tables, independent of selected cuts."""
from collections import Counter,defaultdict
from itertools import product
from math import prod
from fractions import Fraction
from time import perf_counter
from hashlib import sha256
import numpy as np
from ..pipeline import require,wire,signature
from ..cover import subset,all_minima
from ...phase3d2 import cells

T=16
GATE=-(1<<32)


def original(cell,base,table,policy):
    _,cuts,ids,m=cell
    free=[i for i,x in enumerate(cuts[:-1]) if len(x)>1]
    if policy=="middle":
        axis=max(free,key=lambda k:len(cuts[k]))
        return axis,cuts[axis][:len(cuts[axis])//2]
    rival=int(base.argmin())
    low=int(base[rival])
    records=[]
    for i in free:
        prices=sorted((int(table[j,rival]),x) for x,j in zip(cuts[i],ids[i],strict=True))
        left=[x for p,x in prices if p+low-prices[0][0]<T]
        ratio=Fraction(len(prices)-len(left),len(prices))
        if not ratio:left=[x for p,x in prices[:len(prices)//2]]
        entries=(ratio,prices[-1][0]-prices[0][0],len(prices),-i)
        records.append((entries,i,sorted(left)))
    return max(records)[1:]


def dead(cell,h):
    m=cell[3]
    maximum=[np.max(h[tokens],axis=0) for tokens in cell[2]]
    values=sum(maximum)
    values[m]=1<<62
    if int(values.min())<GATE:return True
    for i,x in enumerate(cell[2]):
        choices=h[x]+(values-maximum[i])
        choices[:,m]=1<<62
        if np.all(choices.min(axis=1)<GATE):return True
    return False


def halves(parent,axis,left):
    options=parent[1]
    require(type(axis) is int and 0<=axis<len(options)-1 and type(left) is list and
            all(type(t) is int for t in left) and left==sorted(set(left)) and
            bool(left) and set(left)<set(options[axis]),"split")
    for sub in (left,[x for x in options[axis] if x not in left]):
        enclosed=options[:]
        enclosed[axis]=sub
        yield subset(parent,enclosed)


def curve(rows,roots):
    values=[dict(),dict()]
    mass=Counter()
    directional=[]
    for j,(key,d,axes,b,a,n,z,h) in enumerate(rows):
        price=0 if j<roots else (j-roots)//2+1
        for mode,label in enumerate((b,a)):
            if label:
                for x in product(*axes):
                    num=((x[0]*64+x[1])*64+x[2])*64+x[3]
                    values[mode].setdefault(num,(d,price,n))
        mass["nodes"]+=1
        mass["members"]+=n
        mass["options"]+=sum(map(len,axes))
        mass["depth"+str(d)]+=1
        mass["pop"+str(d)]+=n
        if not b and h>=GATE:directional.append((key,d,axes))
    mass["H_calls"]=len(directional)
    mass["cuts"]=(len(rows)-roots)//2
    full=[]
    for v in values:
        full.append(dict(accepted=len(v),first_single=sum(z[2]==1 for z in v.values()),
             layers=[sum(z[0]<=d for z in v.values()) for d in range(5)],
             charged=[sum(z[1]<=b for z in v.values()) for b in (0,256,2048,8192,16384,32768)]))
    return values,dict(mass),directional,full


def verify(start,g,h,model,policy,version,ledger,trace,limit=4):
    t0=perf_counter()
    require(policy in ("signal","middle") and version in ("vanilla","terminal","prune")
            and type(limit) is int and 0<=limit<=4,"configuration")
    require(type(ledger) is dict and set(ledger)=={"records","proofs"} and
            all(type(x) is list for x in (ledger["records"],ledger["proofs"],trace)),"ledger")
    rows=ledger["records"]
    for data in (trace,ledger["proofs"]):
        require(all(type(r) is list and len(r)>=2 and type(r[0]) is int and
                    0<=r[0]<len(rows) for r in data),"action key")
    proofs=dict(ledger["proofs"])
    change={x[0]:x[1:] for x in trace}
    require(len(proofs)==len(ledger["proofs"]) and len(change)==len(trace),"duplicate evidence")
    queue=[(cell,False) for cell in start]
    index=0
    kinds=Counter()
    for depth in range(limit+1):
        block=[p[0] for p in queue]
        lo=all_minima(block,g)
        relaxed=all_minima(block,h)
        follow=[]
        for (parent,terminal),base,gate in zip(queue,lo,relaxed,strict=True):
            root,options,idx,m=parent
            n=prod(map(len,options))
            bottleneck=int(base.min())
            admits=int(bottleneck>=T)
            floor=int(gate.min())
            claim=admits
            if not admits and floor>=GATE:
                js=[j for j,v in enumerate(base) if v<T]
                expected=model.prove(options,js)
                require(wire(proofs.pop(index,None))==wire(expected),"wrong H")
                claim=int(all(z["weighted"]>0 for z in expected))
            require(index<len(rows) and wire(rows[index])==wire([root,depth,options,admits,claim,n,bottleneck,floor]),
                    "row reconstruction")
            action=change.pop(index,None)
            index+=1
            if terminal:
                require(not claim and floor<GATE and dead(parent,h),"non-dead retired child")
            if terminal or admits or depth==limit or n==1:
                require(action is None,"action not allowed")
                continue
            if action is None:
                axis,left=original(parent,base,g,policy)
                follow.extend((child,False) for child in halves(parent,axis,left))
                continue
            require(floor<GATE and version in ("terminal","prune"),"modified active group")
            name=action[0]
            kinds[name]+=1
            if name=="retire":
                require(version=="prune" and len(action)==1 and dead(parent,h),"retire")
                continue
            require(len(action)==3,"action format")
            one,two=halves(parent,action[1],action[2])
            fresh=[one,two]
            require(int(all_minima(fresh,g)[0].min())>=T and int(all_minima(fresh,h)[1].min())<GATE,
                    "new outcomes")
            if name=="finish":
                require(version=="prune" and dead(two,h),"unsafe ending")
                follow.extend([(one,False),(two,True)])
            else:
                require(name=="rescue" and depth+1==limit,"terminal override")
                i,l=original(parent,base,g,policy)
                prior=list(halves(parent,i,l))
                earlier=0
                for child,f,sig in zip(prior,all_minima(prior,g),all_minima(prior,h),strict=True):
                    if f.min()>=T:
                        require(all(set(a)<=set(b) for a,b in zip(child[1],one[1],strict=True)),"dropped group")
                        earlier+=prod(map(len,child[1]))
                    else:require(sig.min()<GATE,"possible earlier H")
                require(prod(map(len,one[1]))>earlier,"empty improvement")
                follow.extend([(one,False),(two,False)])
        queue=follow
    require(index==len(rows) and not change and not proofs and not queue,"incomplete proof")
    replay=perf_counter()-t0
    v,mass,order,report=curve(rows,len(start))
    return dict(values=v,costs=mass,H_order=order,profile=report,actions=dict(kinds),
                replay_s=replay,credit_s=perf_counter()-t0-replay)


def compare(baseline,other,version):
    a,b=baseline["costs"],other["costs"]
    out={}
    for old,new,label in zip(baseline["values"],other["values"],("F4","H"),strict=True):
        require(old.keys()<=new.keys() and all(new[x][0]<=old[x][0] and new[x][1]<=old[x][1] for x in old),
                "a member was lost or delayed")
        gain=new.keys()-old.keys()
        out[label]=dict(before=len(old),after=len(new),gain=len(gain),multi=sum(new[t][2]>1 for t in gain),
                        gained=sorted(gain),accelerated=sum(new[t][1]<old[t][1] for t in old),
                        earlier=sum(new[t][0]<old[t][0] for t in old))
    require(all(b.get(k,0)<=x for k,x in a.items() if k!="options"),"extra tree costs")
    require(all(b.get("depth"+str(k),0)<=a.get("depth"+str(k),0) for k in range(5)),"depth fee")
    require(wire(baseline["H_order"])==wire(other["H_order"]),"numerical obligations changed")
    if version=="terminal":
        require({k:v for k,v in a.items() if k!="options"}==
                {k:v for k,v in b.items() if k!="options"},"terminal budget")
    return out
