"""Replay every binary outcome of P1 to the prescribed depths, keeping genealogies."""
from collections import Counter
from pathlib import Path
from math import prod
import json
from review import check, move


def sibling(p):
    return (*p[:-1],p[-1]^1)


def terms(root,roots,depth,stats,examples):
    total=prod(root)*roots
    a={}
    def walk(active,first,clean,steps):
        stats["prefixes"]+=1
        h=len(active)
        m=len(clean)
        g=sum(clean.values())
        check(m+h==roots+steps and g+sum(prod(a[p]) for p in active)==total,
              ("conservation",root,active))
        if not active:
            return
        cut=max(sorted(active),key=lambda p:move(a[p])[:2])
        w,_,sides=move(a[cut])
        if w==0:
            return
        check(g>=m*w,("minimum credit",root,w,g,m))
        M=max(prod(a[p]) for p in active)
        check(total<=3*g+(h-m)*M and 3*w>=M,("general",root,h,m,g,w,M))
        if all(len(p)>1 for p in active):
            # All ancestors of a D-leaf were double failures.
            d={p for p in active if not any(p[:i] in first for i in range(1,len(p)))}
            check(2*sum(prod(a[p]) for p in d)<=5*w*len(d)+sum(c-w for c in first.values()),
                  ("paired",root,a,active,w,first,d))
            check(2*total<=7*g+(5*h-6*m)*w,("aggregate",root,h,m,g,w))
            stats["P2"]+=1
            used=Counter()
            pay=set()
            for p in sorted(d):
                v=prod(a[p])
                if 2*v<=5*w:
                    continue
                stats["large"]+=1
                z=sibling(p)
                if z in first:
                    c=first[z]
                    check(c>=v-w and z not in pay,("first",root,p,w,c))
                    pay.add(z)
                    stats["first_credit"]+=1
                    continue
                if z in d:
                    little=z
                    stats["other_child"]+=1
                else:
                    little=(*z,0)
                    stats["niece"]+=1
                check(little in d and prod(a[little])<=2*w,("partner",root,p,w,little,d))
                if prod(a[little])==2*w and move(a[little])[0]==w:
                    check(move(a[p])[:2]==(w,True),("tie",root,p,w))
                    stats["tie"]+=1
                used[little]+=1
                if used[little]==2:
                    stats["double"]+=1
                    trio=[little,sibling(little),sibling(little[:-1])]
                    areas=[prod(a[x]) for x in trio]
                    check(2*sum(areas)<=15*w,("double",root,w,areas))
                    examples.setdefault("double",dict(shape=root,w=w,areas=areas))
            check(all(q<=2 for q in used.values()),"overlap")
        if steps>=depth:
            return
        l,r=(*cut,0),(*cut,1)
        a[l],a[r]=sides
        rest=active-{cut}
        walk(rest|{l,r},first,clean,steps+1)
        if not any(cut[:j] in first for j in range(1,len(cut))):
            first_parent=True
        else:
            first_parent=False
        for keep,remove in ((l,r),(r,l)):
            c=prod(a[remove])
            walk(rest|{keep},{**first,cut:c} if first_parent else first,
                 {**clean,remove:c},steps+1)
        del a[l],a[r]
    for dirty in range(roots+1):
        a={(i,):root for i in range(roots)}
        walk({(i,) for i in range(dirty)}, {}, {(i,):prod(root) for i in range(dirty,roots)},0)


if __name__=="__main__":
    import psutil
    psutil.Process().cpu_affinity([18])
    stats=Counter()
    examples={}
    shapes=[(3,3),(3,6),(3,11),(3,13),(3,23),(11,11,11),(13,13,13),(23,23,23),
            (6,11,13),(3,3,3),(5,5),(7,),(2,5),(5,7),(5,11,23),
            (4,5,7),(3,5,7),(3,3,6),(3,7,12),(2,2,2,5)]
    for root in shapes:
        for r,depth in ((1,7),(2,6)):
            terms(root,r,depth,stats,examples)
    for key in ("first_credit","other_child","niece","tie","double"):
        check(stats[key]>0,key)
    payload=json.dumps(dict(root_shapes=len(shapes),counts=dict(stats),examples=examples),
                       indent=2,sort_keys=True)
    Path(__file__).with_suffix(".json").write_text(payload+"\n",encoding="utf-8")
    print(payload)
