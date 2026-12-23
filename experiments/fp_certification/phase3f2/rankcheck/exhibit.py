"""Construct concrete witnesses on request after a complete proof has checked."""
from .io import need,require,uint
from .logic import atoms
from .scalar import evaluate
from functools import lru_cache


def changes(x,m):
    return ((x^(x>>1))&((1<<max(0,m-1))-1)).bit_count()


def moved(m,n,b,order,paid,desired):
    b=min(m-1,b)
    # Independent of the rejection-run solver. Descend through the suffix quotas.
    if changes(paid,m)<=b:
        selected=paid
    else:
        @lru_cache(None)
        def visit(pos,ones,left,neighbor):
            if pos<0:return 0,0
            result=(-1,0)
            for bit in (0,1):
                extra=int(neighbor!=2 and neighbor!=bit)
                if left<extra or (paid>>pos).bit_count()<ones+bit:continue
                score,bits=visit(pos-1,ones+bit,left-extra,bit)
                if score<0:continue
                offer=(score+bit*((pos+1)**n-pos**n),bits|(bit<<pos))
                if offer>result:result=offer
            return result
        _,selected=visit(m-1,0,b,2)
        visit.cache_clear()
    points=[a.bit_length()-1 for a in atoms(selected)]
    old=[a.bit_length()-1 for a in atoms(paid)]
    perm=[None]*m
    for j in reversed(points):
        i=old.pop()
        need(i>=j,"illegal transfer")
        perm[j]=order[i]
    fixed=set(perm)
    left=iter(a for a in order if a not in fixed)
    result=[next(left) if x is None else x for x in perm]
    inverse={a:i for i,a in enumerate(order)}
    for j in points:
        i=inverse[result[j]]
        need((paid>>i)&1 and set(result[:j])<=set(order[:i]),"transfer without support")
    count=sum((j+1)**n-j**n for j in points)
    need(count==desired and changes(selected,m)<=b,"backtrace")
    return result,selected


class Request:
    def __init__(self,index=None,budget=0,support=None,total=None):
        self.target=tuple(index) if index is not None else None
        self.budget=uint(budget)
        self.support=support
        self.total=total
        self.wanted=None
        self.steps={}
        self.extra={}
        if total is not None:require(uint(total)<=256,"total-budget query limit")
        if support is not None:need(self.target is not None,"a root is needed for a negative")

    def visit(self,key,lower,upper,D,row,proof):
        if self.total is not None:
            a=tuple(x*D for x in lower)
            b=tuple(x*D for x in upper)
            self.steps[a,b]=self.steps.get((a,b),0)+1
        if key!=self.target:return
        q,m,n=key
        j=min(self.budget,len(lower)-1)
        _,_,flag,claimed,mat,_=row
        if n:
            from .bounds import score
            ix=next(i for i,bits in enumerate(claimed) if score(m,n,bits)[j]==lower[j])
            order=list(range(m)) if not ix else proof[:m,2*ix+1].tolist()
            perm,word=moved(m,n,j,order,claimed[ix],lower[j])
        else:perm,word=[],claimed
        self.wanted=dict(root=list(key),budget=self.budget,multiplicity=D,
                         all_lower=[z*D for z in lower],all_upper=[z*D for z in upper],
                         lower=lower[j]*D,upper=upper[j]*D,
                         primal=dict(order=perm,bits=word,cuts=changes(word,max(m,1)) if n else 0))
        # P1 is a certificate for this named word, not for a value function.
        # For one cut some necessary information may be higher order.
        # Silence on an unmet obligation cannot prove lack of domination.
        if n and (self.budget>=2 or m<=2 or (n==1 and self.budget>=1)):
            width=(m+7)//8
            def markers(i):
                return int.from_bytes(mat[width*i:width*(i+1)],"little")
            have=True
            bill=0
            chosen=[]
            for j,t in enumerate(perm):
                if word>>j&1:chosen.append(t)
                else:
                    have=have and bool(markers(t)&(1<<t))
                    bill+=1
                    if n>=2:
                        bill+=len(chosen)
                        have=have and all(markers(x)&(1<<t) for x in chosen)
            # At b=0,m=2 an arbitrary nonempty obstacle already suffices
            # to rule out whole-root acceptance. Do not assign a P1 minimum.
            if self.budget>=2 or self.budget>=m-1 or (n==1 and self.budget>=1):
                self.wanted["P1"]=dict(inclusion_proved=True,negative_types_minimum=bill) if have else dict(
                    inclusion_proved=False,negative_types_minimum=None)
        if self.support is not None:
            need(flag,"no obstruction claimed")
            scope=sorted(self.support)
            need(len(set(scope))==len(scope)<=2 and len(scope)<=n and
                 all(type(x) is int and 0<=x<m for x in scope),"bad type")
            if scope:
                h=(m+7)//8
                def bits(x):return int.from_bytes(mat[x*h:(x+1)*h],"little")
                a,b=scope[0],scope[-1]
                need((bits(a)>>b)&1 or (bits(b)>>a)&1,"type not provided")

    def supplement(self,key,record,val,D):
        if self.total is not None:
            self.extra[key]=(tuple(x*D for x in val),D)
        if key==self.target:
            j=min(self.budget,len(val)-1)
            perm,bits,cuts=record[8][j]
            self.wanted["optimum"]=val[j]*D
            self.wanted["all_optimal"]=[x*D for x in val]
            self.wanted["optimal_primal"]=dict(order=perm if key[2] else [],bits=bits,cuts=cuts)

    def finish(self,model,base,extended):
        obj={}
        if self.target is not None:
            need(self.wanted is not None,"unknown root")
            if self.support is not None:
                self.wanted["negative"]=negative(model,self.target,sorted(self.support))
            if extended and "optimum" not in self.wanted:
                need(self.wanted["lower"]==self.wanted["upper"],"unclosed root")
                self.wanted["optimum"]=self.wanted["lower"]
                self.wanted["all_optimal"]=self.wanted["all_lower"]
                self.wanted["optimal_primal"]=self.wanted["primal"]
            obj["example"]=self.wanted
        if self.total is not None:
            prepared=dict(self.steps)
            if extended:
                for key,L,U,D in base.open:
                    ix=tuple(t*D for t in L),tuple(t*D for t in U)
                    prepared[ix]-=1
                    a,_=self.extra[key]
                    prepared[a,a]=prepared.get((a,a),0)+1
            obj["shared_cut_budget"]=allocate(prepared,self.total)
        return obj


def allocate(allcurves,B):
    out=[0,0]
    for side in (0,1):
        table=[0]*(B+1)
        work=0
        for pair,n in allcurves.items():
            if not n:continue
            need(n>0,"negative multiplicity")
            values=pair[side]
            out[side]+=n*values[0]
            offers=[(b,v-values[0]) for b,v in enumerate(values[:B+1]) if b and v>values[b-1]]
            if not offers:continue
            copies=min(n,B//offers[0][0])
            work+=copies*(B+1)*len(offers)
            require(work<=30000000,"total allocation transition cap")
            for _ in range(copies):
                for j in range(B,0,-1):
                    for fee,gain in offers:
                        if fee>j:break
                        table[j]=max(table[j],table[j-fee]+gain)
        out[side]+=table[-1]
    need(out[0]<=out[1],"total-budget inconsistency")
    return dict(cuts=B,lower=out[0],upper=out[1])


def negative(model,key,support):
    # Recover an actual counterexample from a DP obligation by a separate
    # witness-building max-plus recursion. This does not rely on the issuer.
    q,m,n=key
    w=model.w
    costs=model.prices(model.front(q),m)
    for j in range(w.v):
        if j==m:continue
        dp={(0,0):(0,())}
        for i in range(w.k-1):
            nxt={}
            if support:low=support
            elif m and n:low=[max(range(m),key=lambda t:int(costs[i,t,1,j]))]
            else:low=[]
            for (h,mask),(value,x) in dp.items():
                for a in [m]+low:
                    u=h+(a<m)
                    if u>n or u+w.k-2-i<n:continue
                    signature=mask|(1<<a if a in support else 0)
                    name=u,signature
                    item=(value+int(costs[i,a,1,j]),x+(a,))
                    if name not in nxt or item[0]>nxt[name][0]:nxt[name]=item
            dp=nxt
        cell=dp.get((n,sum(1<<a for a in support)))
        if cell is None:continue
        value,prefix=cell
        margin=value+int(costs[-1,q,1,j])
        if margin>=16:
            x=list(prefix)+[q]
            y=evaluate(w.ints,[x])[0]
            need(max(x)==m and y[j]>y[m],"nonnegative recovered counterexample")
            return dict(input=x,rival=j,reverse_ticks=margin,logit_gap_grid=y[j]-y[m])
    need(False,"missing adverse witness")
