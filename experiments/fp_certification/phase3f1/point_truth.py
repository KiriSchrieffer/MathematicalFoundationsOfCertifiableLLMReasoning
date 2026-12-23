"""Second scalar reference on all ambiguous points and archived top ties.

Integers represent lattice units 2^-149. exp uses alternating rational
enclosures with outward squaring. No MPFR, NumPy arithmetic, or old kernel.
"""
from functools import lru_cache
from math import isqrt
from collections import Counter
import json,sys
from .base import E,OUT,receipt,sha,need,records,source
from .machine import weights

ONE=1<<149
LARGEST=((1<<24)-1)<<253


def round_unit(a,b=1):
    if not a:return 0
    if a<0:return -round_unit(-a,b)
    need(b>0 and a<=LARGEST*b,"range")
    step=max(0,(a//b).bit_length()-24)
    q,r=divmod(a,b<<step)
    q+=int((r<<1)>(b<<step) or ((r<<1)==(b<<step) and q%2==1))
    return q<<step


@lru_cache(None)
def root(d):
    exact=d*ONE**2
    floor=isqrt(exact)
    step=max(0,floor.bit_length()-24)
    n=floor>>step
    cut=((2*n+1)<<step)**2
    return (n+int(4*exact>cut or (4*exact==cut and n%2)))<<step


@lru_cache(None)
def exp_minus(z):
    need(z>=0,"sign of exponential")
    if not z:return ONE
    if z>=128*ONE:return 0
    for precision,steps in [(270,40),(500,80),(1000,130)]:
        scale=1<<precision
        # exp(-z/2^149) = exp(-y)^1024, 0<y<1/8.
        den=ONE<<10
        low=upper=L=U=scale
        for j in range(1,steps+1):
            L,U=z*L//(j*den),-(-z*U//(j*den))
            if j%2:low,upper=low-U,upper-L
            else:low,upper=low+L,upper+U
        low+=-z*U//((steps+1)*den)
        need(0<low<=upper,"series")
        for _ in range(10):
            low=low*low//scale
            upper=-(-upper*upper//scale)
        y=round_unit(low*ONE,scale)
        if y==round_unit(upper*ONE,scale):return y
    raise ArithmeticError("rounding not resolved")


def decode(z):
    exponent=z>>23&255
    mantissa=(z&((1<<23)-1))+(int(exponent>0)<<23)
    need(exponent<255,"finite weight")
    return (-1 if z>>31 else 1)*mantissa*(1<<max(0,exponent-1))


def dot(u,v):
    s=0
    for x,y in zip(u,v,strict=True):
        s=round_unit(s+round_unit(x*y,ONE))
    return s


def mat(x,rows):
    return [dot(x,y) for y in zip(*rows,strict=True)]


def plus(x,y):
    return [round_unit(a+b) for a,b in zip(x,y,strict=True)]


def evaluate(data,query):
    d=len(data["Q"])
    @lru_cache(None)
    def col(i,t):
        r=plus(data["E"][t],data["P"][i])
        return r,mat(r,data["K"]),mat(r,data["V"])
    @lru_cache(None)
    def qhead(t):
        return mat(col(len(data["P"])-1,t)[0],data["Q"])
    def compute(x):
        parts=[col(i,t) for i,t in enumerate(x)]
        q=qhead(x[-1])
        scores=[round_unit(dot(q,p[1])*ONE,root(d)) for p in parts]
        h=[exp_minus(round_unit(max(scores)-z)) for z in scores]
        total=0
        for a in h:total=round_unit(total+a)
        p=[round_unit(a*ONE,total) for a in h]
        y=plus(parts[-1][0],mat(mat(p,[a[2] for a in parts]),data["O"]))
        return mat(y,data["U"])
    return [compute(x) for x in query]


def run(save):
    per={}
    points=json.loads((OUT/"residuals.json").read_bytes())
    for r in points["roots"]:
        seed,q,m,n=r["key"]
        for _,seq,j,sg,digest in r["open"]:
            per.setdefault(seed,[]).append((seq,(j,sg,digest),None))
    for entry in records("short_audit/models.csv"):
        seed=int(entry["seed"])
        if not int(entry["ties"]):continue
        lines=json.loads(source(E/f"results/confirm_v1/proof/{entry['shape']}/{seed}/audit.json"))
        for row in lines["truth"]["ties"]:
            if row["highest"]:per.setdefault(seed,[]).append((row["tokens"],None,row["winners"]))
    stats=Counter()
    for seed,rows in sorted(per.items()):
        k=len(rows[0][0])
        W=weights(f"{k}-64",seed)
        tensors={t:[[decode(x) for x in a] for a in z.view("<u4").tolist()] for t,z in W.items()}
        out=evaluate(tensors,[r[0] for r in rows])
        for (x,expected,tie),y in zip(rows,out,strict=True):
            m=max(x)
            j=max((j for j in range(len(y)) if j!=m),key=lambda j:y[j])
            sg=(y[m]>y[j])-(y[m]<y[j])
            if tie is not None:
                need(sg==0 and [p for p,a in enumerate(y) if a==y[m]]==tie,"tie")
                stats["ties"]+=1
            else:
                key=sha(json.dumps(y,separators=(",",":")).encode())
                need((j,sg,key)==expected,("exact point",seed,x))
                stats["replayed"]+=1
                stats["individual_logits"]+=len(y)
        stats["models"]+=1
    need(stats["replayed"]==815 and stats["ties"]==6,"unresolved points")
    cases=[(1,2,0),(3,2,2),(5,2,2),(ONE+(1<<125),1,ONE),
           (ONE+3*(1<<125),1,ONE+(1<<127)),(ONE-1,1,ONE)]
    for a,b,t in cases:
        need(round_unit(a,b)==t and round_unit(-a,b)==-t,"ties to even")
    need(root(64)==8*ONE and exp_minus(0)==ONE and exp_minus(104*ONE)==0 and
         exp_minus(103*ONE)==1,"tiny exponential")
    stats["exponential_arguments"]=exp_minus.cache_info().currsize
    receipt("point_truth.json",dict(stats),save)
    print(stats)


if __name__=="__main__":run("--save" in sys.argv)
