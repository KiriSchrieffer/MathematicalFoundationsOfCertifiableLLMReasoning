"""Check ordinal endpoints, exact extrema and all costs against synthetic samples."""
from . import oracle as refdp
from .oracle import need,I,MAX,U,ref,hashes,receipt
from .. import rows,check
from itertools import product
from collections import Counter
from pathlib import Path
from argparse import ArgumentParser
from random import Random


def limits(U0,h):
    return [[(refdp.neighbors(z,h)[0],refdp.neighbors(z,h)[-1]) for z in row] for row in U0]


def check_witness(Y,U0,price,witness,h,axis=0):
    if price==len(Y)+1:
        need(witness is None,"unnecessary witness")
        return
    j,mask=witness
    need(mask.bit_count()==price and mask>>len(Y)==0,"witness cost")
    changed=check.witness(Y,U0,limits(U0,h),axis,j,mask)
    candidate=[r.copy() for r in U0]
    for i,x,y in changed:
        need(x in refdp.neighbors(U0[i][axis],h) and y in refdp.neighbors(U0[i][j],h),
            "candidate outside rank radius")
        candidate[i][axis]=x
        candidate[i][j]=y
    need(sum(a!=b for a,b in zip(U0,candidate))==price,"witness support")
    m=[t[axis] for t in candidate]
    r=[t[j] for t in candidate]
    high=[l if a<0 else u for (l,u),a in zip(Y,m)]
    low=[u if a<0 else l for (l,u),a in zip(Y,r)]
    need(ref.dot(high,m)<=ref.dot(low,r),"box witness")


def compare(Y,A,B,h,stats,all_weights=True):
    U0=[list(t) for t in zip(A,B,strict=True)]
    variants=rows.envelope(U0,h)
    intervals=check.variants({"U":U0},h)
    need(intervals==limits(U0,h),"rank interval")
    exhaustive=refdp.verify_small(Y,A,B,h,stats) if all_weights else None
    fees=[]
    records=Counter()
    for side in (False,True):
        expected=refdp.row_states(Y,A,B,h,side)
        states=rows.prices(Y,U0,variants,0,1,side)
        for a,b in zip(expected,states):
            need(all(p[:2]==s[:2] for p,s in zip(a,b)),"extrema")
        exact=refdp.pareto(expected)
        budget,bits=rows.resolve(states,records)
        need(exact["budget"]==budget,"Pareto DP")
        fees.append(budget)
        if bits is not None:
            chosen=rows.evaluate(states,bits)
            need(bits.bit_count()==budget and chosen[0]<=chosen[1],"recoverable")
        stats["program_or_shortcut"]+=1
        stats["interior_budget"]+=int(0<budget<=len(Y))
        stats["max_Pareto_width"]=max(stats["max_Pareto_width"],exact["peak"])
        if exhaustive is not None:
            need(budget==exhaustive["high" if side else "low"],"brute class")
        if not side:
            test=check.terms(Y,U0,intervals,0,1)
            for k in range(-1,len(Y)+1):
                need(check.safe_before(test,k)==(k<budget),"all-budget guarantee")
                stats["budget_questions"]+=1
    low,high,p=rows.judge(Y,U0,variants,0,[1],Counter())
    need([low,high]==fees,"judge")
    check_witness(Y,U0,high,p,h)
    if exhaustive is not None:
        for point,fee in zip(product(*[sorted(set(x)) for x in Y]),exhaustive["points"],strict=True):
            y=[(v,v) for v in point]
            lower,upper,proof=rows.judge(y,U0,variants,0,[1],Counter())
            need(lower==upper==fee,"single point")
            check_witness(y,U0,fee,proof,h)
    return exhaustive


def random_cases():
    rng=Random(123781)
    stats=Counter()
    def near():
        x=rng.choice((0,1,-1,1<<23,-(1<<23),I,I*2,-I,-I//2,U,-U,I//4,3*I))
        return rng.choice(refdp.neighbors(x,8))
    for h,n,repeats in ((0,2,20),(1,2,80),(1,3,60),(1,4,24),(1,5,4),(8,2,4)):
        for case in range(repeats):
            A=[near() for _ in range(n)]
            B=[near() if case%3 else rng.choice(refdp.neighbors(x,8)) for x in A]
            y=[]
            for _ in range(n):
                a=near()
                b=near() if case%4 else a
                y.append(tuple(sorted((a,b))))
            compare(y,A,B,h,stats)
    return dict(stats)


def larger():
    rng=Random(92347)
    result=Counter()
    for n in (6,9,16,32):
        for k in range(24):
            h=(1,8)[k%2]
            Y=[]
            A=[]
            B=[]
            for i in range(n):
                main=rng.choice((-1,1))*rng.randrange(1<<23,1<<24)<<rng.randrange(119,132)
                a=rng.choice((-1,1))*rng.randrange(1<<23,1<<24)<<rng.randrange(123,127)
                Y.append((a,a))
                A.append(main)
                B.append(rng.choice(refdp.neighbors(main,h)))
            compare(Y,A,B,h,result,all_weights=False)
            result["cases"]+=1
    return dict(result)


def endpoint_tests():
    inputs=set()
    for exponent in range(254):
        first=1<<(exponent+23)
        if first>MAX:continue
        for sign in (1,-1):
            x=sign*first
            inputs.update(refdp.neighbors(x,2))
    inputs.update(range(-10,11))
    inputs.update([MAX,-MAX])
    count=0
    for x in sorted(inputs):
        for h in (0,1,8):
            if h and abs(x)==MAX:
                continue
            vals=refdp.neighbors(x,h)
            need(rows.neighbors(x,h)==(vals[0],vals[-1]),"ordinal crossing")
            count+=1
    failures=0
    for fn in (lambda:rows.neighbors(MAX,1),lambda:rows.neighbors(-MAX,1),
              lambda:rows.neighbors(0,-1),lambda:rows.neighbors(I+1,1),
              lambda:rows.neighbors(I,True),lambda:rows.envelope([[4096*I,0]],1)):
        try: fn()
        except (ArithmeticError,ValueError):
            failures+=1
            continue
        raise ArithmeticError("invalid boundary accepted")
    return dict(allowed=count,rejected=failures)


def examples():
    stats=Counter()
    base=(I+3*U,0)
    opponent=(0,I+U)
    detail=[]
    for last in (0,U//2,-U//2):
        y=[(I,I)]*(3 if last else 2)
        a=(*base,last) if last else base
        b=(*opponent,last) if last else opponent
        data=compare(y,a,b,1,stats)
        need(data["low"]==data["high"]==(1 if last else 2),"gap-only counterexample")
        states=refdp.row_states(y,a,b,1,False)
        fixes=[]
        for selected in (1,2):
            l,r=rows.evaluate(states,selected)
            fixes.append(((l-I)//U,(r-I)//U))
        detail.append(dict(suffix=last,values=fixes,common=data))
    need(detail[1]["values"]==[(2,2),(4,2)] and detail[2]["values"]==[(2,0),(2,2)],
         "suffix sensitivity")
    # The hidden states arise in a true K=2 Max-of-K graph.
    zero=[[0,0],[0,0]]
    w=dict(E=[[-7*I//2,0],[I//2,I]],P=zero,Q=zero,K=zero,V=[[I,0],[0,0]],O=[[I,0],[0,0]],
           U=[[I,I],[0,U]])
    vals=[ref.forward(w,x) for x in ([0,1],[1,1])]
    need(vals==[[-I,-I+U],[I,I+U]],"quantifier model")
    gap=compare([(-I,I),(I,I)],(I,U),(I,0),1,stats)
    need(gap["points"]==[1,1] and gap["joint_bad"]==3 and
         gap["pointwise_failures"]==[0,2,2] and gap["common_max_failures"]==[0,1,1],"joint failure")
    certificate=compare([(I,2*I),(0,0)],(I,0),(I,0),1,stats)
    need(certificate["joint_bad"]==0 and certificate["high"]==3,"independent ranges")
    lower=compare([(I,2*I),(0,0)],(I+2*U,0),(I,0),1,stats)
    need(lower["low"]==0 and lower["points"]==[1,1],"false per-corner lower")
    # A paid row crossing both zero intervals must be allowed to choose zero.
    mixed=compare([(-I,I),(0,0)],(1,0),(-1,0),8,stats)
    need(mixed["high"]==1,"zero endpoint")
    return dict(shared_mask=detail,quantifiers=dict(weights=w,logits=vals,results=gap),
              duplicate_columns=certificate,optimistic_gap=lower,requires_zero=mixed,totals=dict(stats))


def main():
    parser=ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    files=[Path(__file__),*(Path(m.__file__) for m in (refdp,ref,rows,check))]
    src=hashes(files)
    report=dict(sources=src,endpoints=endpoint_tests(),examples=examples(),tiny=random_cases(),larger=larger())
    need(hashes(files)==src,"source drift")
    receipt("readout.json",report,args.write)
    print(report["endpoints"],report["tiny"],report["larger"])


if __name__=="__main__":
    main()
