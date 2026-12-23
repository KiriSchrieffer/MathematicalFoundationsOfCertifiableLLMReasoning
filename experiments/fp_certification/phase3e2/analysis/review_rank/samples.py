"""Independent scalar binary32 replay for the saved uniform and stress inputs."""
import argparse
from collections import Counter
from functools import lru_cache
from math import isqrt
from source import HERE,check_cpu,require,output,wire,name,jobs,Evidence,report_failure

ONE=1<<149
MAX=((1<<24)-1)<<253


def dyadic(x,bits=0):
    a=abs(x)
    kept=max(0,a.bit_length()-bits-24)
    power=bits+kept
    if power:
        high=a>>power
        r=(a-(high<<power))<<1
        bound=1<<power
        a=(high+int(r>bound or (r==bound and high&1)))<<kept
    if a>MAX:raise ArithmeticError("binary32 overflow")
    return -a if x<0 else a


def ratio(a,b):
    if b<=0:raise ArithmeticError("nonpositive denominator")
    n=abs(a)
    bit=max(0,(n//b).bit_length()-24)
    d=b<<bit
    q,r=divmod(n,d)
    q=(q+int(2*r>d or (2*r==d and q&1)))<<bit
    if q>MAX:raise ArithmeticError("binary32 quotient overflow")
    return -q if a<0 else q


def sqrt32():
    x=32<<42
    a=isqrt(x)
    return (a+int(4*x>(2*a+1)**2))<<128


def exp_shift(x):
    if x==0:return ONE
    if x>0:raise ArithmeticError("positive exponential gap")
    if x<=-150*ONE:return 0
    mag=-x
    for bits,depth in ((192,40),(384,72),(768,126)):
        unit=1<<bits
        # y=mag/2^157; for 0<=y<1 use the alternating exponential tail
        # 1-y/j*(1-y/(j+1)*(...)), with every starting tail in [0,1].
        lo,hi=0,unit
        for j in range(depth,0,-1):
            q=j<<157
            lo,hi=unit-(mag*hi+q-1)//q,unit-(mag*lo)//q
        for _ in range(8):
            lo=(lo*lo)>>bits
            hi=(hi*hi+unit-1)>>bits
        a=dyadic(lo,bits-149)
        b=dyadic(hi,bits-149)
        if a==b:return a
    raise ArithmeticError("unresolved exponential")


def add(u,v):return tuple(dyadic(i+j) for i,j in zip(u,v,strict=True))


def dot(u,v):
    s=0
    for a,b in zip(u,v,strict=True):
        s=dyadic(s+dyadic(a*b,149))
    return s


def linear(u,columns):return tuple(dot(u,col) for col in columns)


def check(e):
    w=e.w
    cols={k:tuple(zip(*w[k],strict=True)) for k in "QKVOU"}
    @lru_cache(None)
    def embed(i,t):return add(w["P"][i],w["E"][t])
    @lru_cache(None)
    def key(i,t):return linear(embed(i,t),cols["K"])
    @lru_cache(None)
    def val(i,t):return linear(embed(i,t),cols["V"])
    @lru_cache(None)
    def query(q):return linear(embed(e.k-1,q),cols["Q"])
    scale=sqrt32()
    @lru_cache(None)
    def score(q,i,t):return ratio(dot(query(q),key(i,t))*ONE,scale)
    exp=lru_cache(None)(exp_shift)
    n=Counter()
    for kind,x,_,_,rival,gap,_ in e.samples["rows"]:
        require(kind in ("uniform","stress0","stress1") and len(x)==e.k and
                all(type(a) is int and 0<=a<e.v for a in x),"invalid sample")
        q=x[-1]
        s=[score(q,i,a) for i,a in enumerate(x)]
        h=[exp(dyadic(z-max(s))) for z in s]
        den=0
        for u in h:den=dyadic(den+u)
        weights=[ratio(u*ONE,den) for u in h]
        z=linear(weights,zip(*(val(i,t) for i,t in enumerate(x)),strict=True))
        actual=linear(add(embed(e.k-1,q),linear(z,cols["O"])),cols["U"])
        m=max(x)
        j=max((u for u in range(e.v) if u!=m),key=actual.__getitem__)
        require(j==rival and actual[m]-actual[j]==gap,"rival or integer gap changed")
        n[kind]+=1
        n[kind+"_positive"]+=int(gap>0)
        n[kind+"_tie"]+=int(gap==0)
    for k in ("uniform","stress0","stress1"):
        require(n[k]==e.samples["counts"].get(k,0),"sample sizes")
    require(n["uniform"]==256 and n["uniform_positive"]==e.samples["counts"]["strict"]
            and n["uniform_tie"]==e.samples["counts"]["tie"],"uniform census")
    record=dict(id=name(e.job),weights=e.identity,sample_digest=e.audit["ranks"]["samples"],
                counts=n,unique_exp=exp.cache_info().currsize,total=len(e.samples["rows"]))
    for f in (embed,key,val,query,score,exp):f.cache_clear()
    return record


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cpu",type=int,required=True)
    ap.add_argument("--shard",type=int,default=0)
    ap.add_argument("--parts",type=int,default=1)
    ap.add_argument("--resume",action="store_true")
    a=ap.parse_args()
    check_cpu(a.cpu)
    group=jobs()
    # Process every long shape first. No result-dependent truncation.
    group.sort(key=lambda v:v["entry"]["shape"] in ("4-64","5-64"))
    done=0
    for i,item in enumerate(group):
        if i%a.parts!=a.shard:continue
        check_cpu(a.cpu)
        tag=name(item)
        path=HERE/"arithmetic"/(tag+".json")
        try:
            if not (a.resume and path.exists()):output(path,wire(check(Evidence(item))))
        except Exception as exc:
            report_failure("arithmetic",tag,exc)
            raise
        done+=1
        if done%8==0 or done==1:print(tag,done,flush=True)


if __name__=="__main__":main()
