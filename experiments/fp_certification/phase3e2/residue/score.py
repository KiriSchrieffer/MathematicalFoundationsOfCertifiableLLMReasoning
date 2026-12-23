"""Post-seal audit and statistics. A stem count is per distinct (direction,Z)."""
from math import prod
from itertools import product
from collections import Counter
from ...phase3c import arithmetic as fp
from ..trial.config import require,signature


def results(w,table,record):
    """Form groupwise votes first. Member truth is only a final independent check."""
    d=len(w["O"])
    rows=[]
    source=record["model"]
    for item in record["body"]:
        i=item["group"]
        g=table["groups"][i]
        directions=item["directions"]
        count=g["mass"]
        unsealed=any(s["states"] is None for s in directions)
        costs=[s for s in directions if s["states"] is not None]
        paid=sum(sum(s["masses"]) for s in costs)
        states=[state for di in costs for state in di["states"]]
        tight=wins=0
        old,linked=[],[]
        for seq in states:
            a,b=d,d
            require(len(seq)==d,"incomplete length grid")
            for r,step in enumerate(seq):
                current=step["old"]
                lnk=step["suffix"]["value"] if r else step["floor"]
                require(lnk>=current,"relaxation failure")
                tight+=int(lnk>current)
                wins+=int(lnk>0>=current)
                if current>0:a=min(a,r)
                if lnk>0:b=min(b,r)
            old.append(a)
            linked.append(b)
        def maxpaid(prices):return d if unsealed else max(prices,default=0)
        a,b=maxpaid(old),maxpaid(linked)
        require(a>=b,"previous ambiguity")
        row=dict(no=i,signature=item["identity"],mass=count,free=sum(len(axis)>1 for axis in g["axes"]),
                 directions=len(directions),cap=item["cap"],blocked=unsealed,partial_symbols=paid,
                 partial_states=len(states),suffixes=len(states)*(d-1),tighter=tight,new_steps=wins,
                 minimum_old=a,minimum_linked=b,pay_old=sum(old) if a<d else -1,
                 pay_linked=sum(linked) if b<d else -1,H=g["votes"]["H"],N=g["votes"]["N"],
                 prior=g["votes"]["prior"],before=g["votes"]["aggregate31"],
                 span31=g["votes"].get("W_span31_phase",False) or g["votes"].get("Z_span31_phase",False),
                 zero=b==0,narrow=b<=d//2,mid=b<=3*d//4,linked=b<d,memoryless=a<d,
                 linked_only=b<d and a==d,
                 newly=b<d and not g["votes"]["aggregate31"],
                 newly_mid=b<=3*d//4 and not g["votes"]["aggregate31"])
        rows.append(row)
    return rows


def cross(w,table,record):
    """Compare every candidate prefix/suffix claim to direct arithmetic after sealing."""
    counts=Counter()
    rows=results(w,table,record)
    r,s,v=fp.front(w)
    U=list(zip(*w["U"],strict=True))
    O=list(zip(*w["O"],strict=True))
    for out,item in zip(rows,record["body"],strict=True):
        g=table["groups"][item["group"]]
        pos=neg=ties=0
        charges={}
        for x in product(*g["axes"]):
            q=x[-1]
            m=max(x)
            scores=[y[t] for t,y in zip(x,s[q],strict=True)]
            h=[fp.exp_neg(fp.rn(z-max(scores))) for z in scores]
            den=0
            for e in h:den=fp.rn(den+e)
            z=tuple(fp.linear([fp.rn(t*fp.ONE,den) for t in h],[row[c] for row,c in zip(v,x,strict=True)]))
            y=fp.add(r[q],fp.linear(z,w["O"]))
            logits=fp.linear(y,w["U"])
            actual=min(logits[m]-a for i,a in enumerate(logits) if i!=m)
            pos+=int(actual>0)
            neg+=int(actual<0)
            ties+=int(actual==0)
            require(not out["linked"] or actual>0,"false group acceptance")
            charges[z]=y
        out.update(all_strict=pos==out["mass"],positive=pos,negative=neg,ties=ties)
        counts.update(members=pos+neg+ties)
        for packet in item["directions"]:
            if packet["states"] is None:continue
            # Independent checker has proved the Z digest and partition.
            # Reconstruct selected ordered Z values by the certified adverse corners.
            from . import replay
            c=object.__new__(replay.v.Checker)
            c.s,c.v,c.O,c.U,c.r=s,v,O,U,r
            j=packet["rival"]
            data=replay.basis(c,g["axes"],m,q)
            pts=replay.unresolved(c,m,q,j,g["axes"],data,packet["price"],item["cap"])
            states=set()
            for x in pts:
                scores=[y[t] for t,y in zip(x,s[q],strict=True)]
                h=[fp.exp_neg(fp.rn(u-max(scores))) for u in scores]
                D=0
                for e in h:D=fp.rn(D+e)
                states.add(tuple(fp.linear([fp.rn(t*fp.ONE,D) for t in h],[row[c] for row,c in zip(v,x,strict=True)])))
            require(signature(sorted(states))==packet["z"],"Z replay")
            for z,record0 in zip(sorted(states),packet["states"],strict=True):
                y=charges[z]
                gap=fp.dot(y,U[m])-fp.dot(y,U[j])
                for n,state in enumerate(record0):
                    k=len(y)-n
                    pre=fp.dot(y[:k],U[m][:k])-fp.dot(y[:k],U[j][:k])
                    cert=state["suffix"]["value"] if n else state["floor"]
                    require(state["floor"]<=pre and state["old"]<=cert<=gap,"incorrect signed bound")
                    counts["audited"]+=1
    return rows,dict(counts)
