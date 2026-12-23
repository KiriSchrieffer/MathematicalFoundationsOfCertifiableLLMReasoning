"""Small reproducible witnesses to quantifier and budget changes."""
from .base import need,receipt
from .language import Language,literal
from .point_truth import evaluate,ONE
from itertools import permutations,product
import sys


def fixed(m,n,edges):
    out={}
    for order in permutations(range(m)):
        bad={max(order.index(j) for j in range(m) if e>>j&1) for e in edges}
        row=[0]*m
        for z in product((0,1),repeat=m):
            if any(z[i] for i in bad):continue
            cost=sum(s!=t for s,t in zip(z,z[1:]))
            value=sum(v*((i+1)**n-i**n) for i,v in enumerate(z))
            for b in range(cost,m):row[b]=max(row[b],value)
        out["".join(map(str,order))]=row
    return out


def cone(m,n,edges):
    possibilities=range(1,1<<m)
    single={x for x in range(m) if 1<<x in edges}
    cand=[x for x in range(m) if x not in single]
    sizes=sorted(sum(((1<<x)|(1<<b)) not in edges for b in single) for x in cand)
    caps=[d+i for i,d in enumerate(sizes,1)]
    values=[0]*m
    for z in possibilities:
        if any((z>>i).bit_count()>sum(x>i for x in caps) for i in range(m)):continue
        cost=sum((z>>i^z>>(i+1))&1 for i in range(m-1))
        value=sum((i+1)**n-i**n for i in range(m) if (z>>i)&1)
        for j in range(cost,m):values[j]=max(values[j],value)
    if edges:values[0]=0
    return values


def finite_quantifiers():
    p=fixed(3,2,[1,2,5])
    best=list(map(max,zip(*p.values(),strict=True)))
    need(best==[0,1,3]==cone(3,2,[1,2,5]) and p["120"]==[0,0,3] and
         not any(row==best for row in p.values()),"one order counterexample")
    q=fixed(3,2,[1,4])
    need(q["012"]==[0,0,3] and q["102"][1]>=1,"movement")
    # A pair of hidden point masses, exactly one must be marked.
    need(literal(2,1,[1])==literal(2,1,[2])==(0,1),"constrained world")
    need(literal(2,1,[])==(2,2) and literal(2,1,[1,2])==(0,0),"independent extremes")
    # The support-wise pointwise equality cannot be inferred just from pure points.
    lower=cone(3,2,[3,4])
    higher=literal(3,2,[3])
    need(lower==[0,8,8] and higher==(0,5,6),"wrong relative direction")
    need(Language(4,[1,4,7,8,11]).values(3)==(0,1,19,19),"known tight saturation")
    # Whole-root rejection: never collapse to pure symbols automatically.
    need(literal(3,3,[7])==(0,8,8),"triple")
    return dict(order_table=p,all_orders=best,inner_position=lower,actual=higher)


def domain():
    checks=0
    from math import comb
    for k in range(2,7):
        for size in range(2,7):
            data={}
            for word in product(range(size),repeat=k):
                q=word[-1]
                m=max(word)
                rest=[x for x in word[:-1] if x<m]
                n=len(rest)
                rank=max(rest,default=-1)+1
                key=q,m,n,rank
                data[key]=data.get(key,0)+1
            for q in range(size):
                for m in range(q,size):
                    need(data.pop((q,m,0,0))==1,"n0")
                    for n in range(1,k-(m>q)):
                        for i in range(1,m+1):
                            need(data.pop((q,m,n,i))==comb(k-1,n)*(i**n-(i-1)**n),"mass")
                            checks+=1
            need(not data,"forgotten words")
    return checks


def m_shift():
    cases=[]
    for emb,scale in ((16,4),(8,5)):
        W={a:[[v*ONE]] for a,v in [("Q",scale),("K",scale),("V",0),("O",0)]}
        W.update(E=[[emb*ONE],[ONE]],P=[[0],[0]],U=[[0,ONE]])
        result=evaluate(W,[(1,1)])[0]
        need(result==[0,ONE],"actual graph")
        from .point_truth import exp_minus
        wrong_peak=(emb-1)*scale*scale*ONE
        need(exp_minus(wrong_peak)==0,"underflow")
        cases.append(dict(embedding=emb,weight=scale,actual=scale**2,reference=emb*scale**2))
    return cases


def run(save):
    obj=dict(summary=dict(domain_ranks=domain()),quantifiers=finite_quantifiers(),shift=m_shift())
    receipt("stress.json",obj,save)
    print(obj)


if __name__=="__main__":run("--save" in sys.argv)
