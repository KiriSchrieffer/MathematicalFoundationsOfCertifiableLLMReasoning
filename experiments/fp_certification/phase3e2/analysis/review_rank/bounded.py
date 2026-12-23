"""Which measured b=1,2 optima dominate, beyond observing pairwise wins?

The full-budget theorem is used only at full budget or where the complete
word can be paid for. Explicit bounded counterexamples use a deterministic
tie resolution among equally valuable position words.
"""
from source import *
from layout import stream,unpack,CHOICES
from position import reorder,dominance
from functools import lru_cache
from math import comb
import argparse


@lru_cache(maxsize=30000)
def witness(m,n,p):
    s=len(p)
    if not s:return ((0,()),(0,()))
    h=0
    for j,x in enumerate(reversed(p),1):
        if x!=m-j+1:break
        h=j
    # Select the numerically largest rank bitmask in exact ties, as in the independent DP.
    pre=s**n
    tail=m**n-(m-h)**n
    one=(pre,tuple(range(1,s+1))) if pre>tail else (tail,tuple(range(m-h+1,m+1)))
    positions=(*range(1,s-h+1),*range(m-h+1,m+1))
    value=(s-h)**n+tail
    mask=(1<<(s-h))-1+(((1<<h)-1)<<(m-h))
    for j,x in enumerate(p):
        terms=s-j
        contender=(x+terms-1)**n-(x-1)**n
        w=((1<<terms)-1)<<(x-1)
        if (contender,w)>(value,mask):
            value,mask=contender,w
            positions=tuple(range(x,x+terms))
    return one,(value,positions)


def check(e):
    baseline,flags=unpack(e)
    allmon={1:Counter(),2:Counter()}
    sample={}
    for q,t in stream(e):
        for m in range(max(1,q),e.v):
            upper=e.k-int(m>q)
            for n in range(2,upper):
                D=t[m,n,:m]
                if not (D[:,0].min()<0<=D[:,0].max()):continue
                deg,cap,N,C,c,P,p=D.T.tolist()
                u=tuple(x for x in cap if x>0)
                s=len(u)
                require(0<s<m,"nontrivial")
                orders=[list(range(m)),C,P,baseline[1,q,m,:m].tolist()]
                rows=(N,c,p,[v>=3 for v in flags[1,q,m,n,1:m+1]])
                good=[tuple(i+1 for i,y in enumerate(seq) if y) for seq in rows]
                known_universal=good[1]==u
                hidden_isolated=any(seq[-1] for seq in rows)
                # A full-budget universal order has mandatory word at ranks u.
                two_ok=known_universal and sum(a!=b for a,b in zip(c,c[1:]))<=2
                choices=[witness(m,n,v) for v in good]
                caps=witness(m,n,u)
                for j in range(2):
                    d=allmon[j+1]
                    d["eligible"]+=1
                    pay=[z[j][0] for z in choices]
                    who=max(range(3),key=pay.__getitem__)
                    tight=(pay[who]==caps[j][0])
                    if not tight:continue
                    d["tight"]+=1
                    positions=[z[j][1] for z in choices]
                    win=positions[who]
                    if j==1:
                        state="guaranteed" if two_ok else "excluded"
                    elif len(win)<s:
                        state="excluded"
                    elif win[-1]==m:
                        # This strategy accepts a terminal block consisting of every A.
                        state="guaranteed"
                    elif u[-1]<m:
                        # All A pass as the initial block, and no symbol can be isolated.
                        state="guaranteed"
                    elif n==2 or hidden_isolated:
                        state="excluded"
                    else:
                        # D(a)=B need not imply complete isolation for n>2.
                        state="unknown"
                    d[state]+=1
                    if state=="guaranteed":
                        # Check against measured rank policies in the separate general DP audit.
                        continue
                    adapted=[(reorder(pi,before,after),after)
                              for pi,before,after in zip(orders,good,positions,strict=True)]
                    cases=[]
                    for h,(order,support) in enumerate(adapted):
                        if h==who:continue
                        evidence=dominance(*adapted[who],(order,support),n)
                        if evidence is not None:cases.append((h,evidence))
                    if not cases:continue
                    d["omits"]+=1
                    d["omits_NCP"]+=int(any(x<3 for x,y in cases))
                    d["omits_N"]+=int(any(x==0 for x,y in cases))
                    d["unknown_and_omits"]+=int(state=="unknown")
                    h,low=cases[0]
                    if j+1 not in sample:
                        sample[j+1]=dict(q=q,m=m,n=n,winner=who,omits=h,original=orders,
                            passed=good,selected=positions,moved=[seq[0] for seq in adapted],
                            cap=u,score=[z*comb(e.k-1,n) for z in pay],reason=state,
                            low=low,x=[*low,*([low[-1]]*(n-len(low))),*([m]*(e.k-n-1)),q])
    for b,d in allmon.items():
        primary=json.loads(read(HERE/"orders"/(name(e.job)+".json")))["dominance"][str(b)]
        require(d["tight"]==primary["tight_informative"] and
                d["omits"]==primary["upper_and_omits_informative"] and
                d["omits_N"]==primary.get("info_upper_omits_natural",0),"finite tie counts")
        require(d["guaranteed"]+d["excluded"]+d["unknown"]==d["tight"],"partition")
    return dict(model=name(e.job),weights=e.identity,by_cut=allmon,examples=sample)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cpu",required=True,type=int)
    ap.add_argument("--parts",type=int,default=1)
    ap.add_argument("--shard",type=int,default=0)
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    check_cpu(args.cpu)
    for i,job in enumerate(jobs()):
        if i%args.parts!=args.shard:continue
        tag=name(job)
        path=HERE/"bounded"/(tag+".json")
        if args.resume and path.exists():continue
        try:output(path,wire(check(Evidence(job))))
        except Exception as exc:
            report_failure("bounded",tag,exc)
            raise
        if i%15==0:print(i+1,tag,flush=True)


if __name__=="__main__":main()
