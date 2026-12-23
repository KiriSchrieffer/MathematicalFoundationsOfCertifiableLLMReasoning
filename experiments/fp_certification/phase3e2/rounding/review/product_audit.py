"""Independent exhaustive and full-width checks on the shared product theorem."""
from .runtime import receipt,digest,HERE
from . import product as solver,product_check as verify
from .. import transfer
from .... import preflight as ref
from dataclasses import replace
from random import Random
from collections import Counter
from pathlib import Path
from argparse import ArgumentParser

I=solver.I
MAX=solver.MAX
U=I>>23
rng=Random(30458)


def need(status,information="common-product check"):
    if not status:
        raise ArithmeticError(information)


def successor(x):
    mag=x if x>=0 else -x-1
    return x+(1<<max(0,mag.bit_length()-24))


def next_values(first,n):
    out=[first]
    for k in range(n-1):
        x=successor(out[-1])
        if x>MAX:
            break
        out.append(x)
    return out


def floor_checks():
    tests=0
    for bit in (1,2,3,5,10,53,100,167,297,468):
        for _ in range(300):
            n=rng.randrange(100)
            a,b=[rng.randrange(-(1<<bit),1<<bit) for _ in range(2)]
            m=rng.randrange(1,1<<bit)
            value=sum((a*i+b)//m for i in range(n))
            need(value==solver._floor_sum(n,m,a,b)==verify._sum(n,a,b,m),"Euclidean recurrence")
            tests+=1
    return tests


def inspect(l,h,a,b,counts,values=None,ap=True):
    p=solver.prove_product(l,h,a,b)
    need(p.value==solver.exact_product(l,h,a,b))
    need(verify.verify_product(l,h,a,b,p))
    counts["domains"]+=1
    counts["crossing_zero"]+=int(l<0<h)
    counts["negative_case"]+=int(a<0 or b<0)
    counts["exact_positive"]+=int(p.value>0)
    if ap:
        x=transfer.times((l,h),a)
        y=transfer.times((l,h),b)
        d=min(l*(a-b),h*(a-b))
        loose=transfer.minimum(x,y,d,I)[0]
        need(loose<=p.value,"AP relaxation")
        counts["AP_comparisons"]+=1
        counts["strict_over_AP"]+=int(p.value>loose)
        counts["positive_only_exact"]+=int(p.value>0>=loose)
    if values is not None:
        actual=[ref.rn(u*a,I)-ref.rn(u*b,I) for u in values]
        need(min(actual)==p.value,(l,h,a,b,min(actual),p))
        need(p.witness in values)
        counts["explicit_values"]+=len(values)
        for t in {0,p.value,p.value-1,p.value+1,rng.choice(actual),max(actual)}:
            expected=sum(x<=t for x in actual)
            got=verify.count_product_at_most(l,h,a,b,t)
            need(got==expected,(l,h,a,b,t,expected,got))
            counts["explicit_counts"]+=1
    else:
        high=verify.count_product_at_most(l,h,a,b,2*MAX)
        need(high==sum(n for x,n,s,W,V in solver._segments(l,h,a,b)),"domain size")
        counts["covered_float_occurrences"]+=high
    return p


def broad():
    count=Counter()
    cases=[]
    for l,h in [(-MAX,MAX),(0,MAX),(-MAX,-1),(-I,I),(0,1<<23),(1<<23,I)]:
        for a,b in ((0,0),(I,0),(0,I),(I,I-(U>>1)),(-I,-I+(U>>1)),(1,2),
                    (I,I//4),(I//2,-I//2),(I-(U>>1),I-179*(U>>1))):
            p=inspect(l,h,a,b,count,ap=False)
            cardinality=verify.count_product_at_most(l,h,a,b,2*MAX)
            if (l,h)==(-MAX,MAX):
                need(cardinality==2*0x7f7fffff+1)
                cases.append(dict(weights=[a,b],value=p.value,witness=p.witness,size=cardinality))
    return dict(counts=count,entire_finite_binary32=cases)


def transitions():
    stats=Counter()
    for g in range(254):
        unit=1<<g
        power=1<<(g+23)
        for side in (-1,1):
            vals=next_values(side*power-7*unit,24)
            for a,b in ((I+2*U,I+U),(I//4,I),(-I,-I+(U>>1)),(1,2),(I,-I)):
                inspect(vals[0],vals[-1],a,b,stats,vals)
    return stats


def narrow():
    stats=Counter()
    for c in range(1600):
        if c%5==0:
            first=rng.randint(-25,8)
        else:
            exp=rng.randrange(0,225)
            first=rng.choice((-1,1))*rng.randrange(1<<23,1<<24)<<exp
        vals=next_values(first,rng.randrange(1,94))
        a,b=(rng.choice((-1,1))*rng.randrange(1<<23,1<<24)<<rng.randrange(0,145)
             for _ in range(2))
        if c%4==0:
            b=successor(a)
        elif c%7==0:
            a=I+rng.randint(-10,10)*U
            b=I+rng.randint(-10,10)*U
        inspect(vals[0],vals[-1],a,b,stats,vals)
    return stats


def adversarial():
    examples=[]
    for a,b in ((I+2*U,I+U),(I+U,I+2*U),(-I-U,-I-2*U)):
        stats=Counter()
        vals=[I,I+U]
        proof=inspect(*vals,a,b,stats,vals)
        examples.append(dict(weights=[a,b],lower=proof.value,attained_at=proof.witness))
    a,b=I+2*U,I+U
    certificate=solver.prove_product(I,I+U,a,b)
    invalid=[replace(certificate,value=t) for t in (0,U+1,True)]
    invalid.extend(replace(certificate,witness=t) for t in (I+1,I-U,I+2*U,True))
    for p in invalid:
        try:
            verify.verify_product(I,I+U,a,b,p)
        except ValueError:
            continue
        raise ArithmeticError("bad proof accepted")
    # An attainable value can still be nonminimal.
    c=solver.prove_product(I,2*I,I,0)
    try:
        verify.verify_product(I,2*I,I,0,replace(c,value=2*I,witness=2*I))
    except ValueError:
        pass
    else:
        raise ArithmeticError("nonminimal witness accepted")
    bad=[(0,MAX,2*I,0),(I,I-1,0,0),(1,I+1,0,0),(0,I,True,0),(0,I,I+1,I)]
    for args in bad:
        try:
            solver.exact_product(*args)
        except ValueError:
            continue
        raise ArithmeticError("bad input")
    return dict(small=examples,rejected=len(invalid)+1+len(bad))


def main():
    args=ArgumentParser()
    args.add_argument("--write",action="store_true")
    opts=args.parse_args()
    src=[Path(__file__),HERE/"runtime.py",*(Path(m.__file__) for m in (solver,verify,transfer,ref))]
    hashes=digest(src)
    result=dict(sources=hashes,floor_sums=floor_checks(),wide=broad(),
                transitions=transitions(),near=narrow(),faults=adversarial())
    need(digest(src)==hashes,"source drift")
    receipt("product.json",result,opts.write)
    print(result["transitions"],result["near"],result["wide"]["counts"])


if __name__=="__main__":
    main()
