"""Exact arithmetic checks for the weighted projection, upper witnesses and L/N constants."""
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import json
import math
import random


def check(cond,details):
    if not cond:
        raise ArithmeticError(details)


def sqrt_upper(t,k=10**9):
    return Q(math.isqrt((t.numerator*k*k)//t.denominator)+1,k)


def proof_constants(out):
    records=[]
    for r,gamma in [(256,Q(1025,1024)),(512,Q(385,384)),
                    (1024,Q(501,499)),(131072,Q(251,249))]:
        C=gamma**2+(1+gamma)**2
        d=C/(r-1)**2
        lhs=8*(sqrt_upper(r*d)+2*(1+gamma)*sqrt_upper(2*d+(gamma-1)/2))**2+2*r*d
        rhs=1-(2*gamma**2+1)**2/(4*C)
        check(lhs<rhs,(r,lhs,rhs))
        records.append(dict(r=r,c=str(gamma/(1+gamma)),upper_left=str(lhs),right=str(rhs)))
    out["L10"]=records
    # Recover polynomial coefficients by exact multiplication of the two
    # linear polynomials in the interval parametrization.
    def mult(f,g):
        a=[Q(0)]*(len(f)+len(g)-1)
        for i,x in enumerate(f):
            for j,y in enumerate(g):
                a[i+j]+=x*y
        return a
    def power(f,d):
        a=[Q(1)]
        for _ in range(d):
            a=mult(a,f)
        return a
    def certificate(c,n):
        d=len(c)-1
        low=None
        for j in range(n):
            result=[Q(0)]*(d+1)
            for k,x in enumerate(c):
                term=mult(power([Q(j,n),Q(j+1,n)],k),power([1,1],d-k))
                result=[r+x*y for r,y in zip(result,term)]
            check(min(result)>0,("interval",n,j,result))
            low=min(result) if low is None else min(low,min(result))
        return str(low)
    small={}
    for r,g,n1,n2 in ((6,Q(7,8),2,4),(7,Q(16,17),1,8),(8,Q(50,51),1,16)):
        p=r-1
        b=(1+g)**2
        v=(1-g)*r/2
        one=[g**2*p*p-b*p,-2*g**3*p+b*g,g**4+b*b]
        two=[v*p*p,g*g*p*p-2*v*p*g-2*b*p,
             v*g*g-2*g**3*p+2*b*g,g**4+b*b]
        small[r]=dict(c=str(g/(1+g)),first=certificate(one,n1),second=certificate(two,n2))
    out["small"]=small
    total=0
    for r in range(10,1001):
        gamma=1+Q(r-10,2*(r-2)*r*(r-1))
        L0=gamma**2-(gamma-1)*(1+2*gamma)*r*(r-1)/2
        check(L0*(r-1-gamma)>=2*(1+gamma)**2,("L6",r,gamma))
        total+=1
    out["L6_sanity"]=total
    # Degree-6 identity, hence seven distinct rational evaluations suffice.
    coeffs=(-8,106,-290,134,254,-97,9)
    positive=(222372,2493607,1701703,410680,41072,2195,143)
    for h in range(7):
        m=Q(1+h,9+2*h)
        U=m**3/2-(8-m)*m**4/8
        polynomial=sum(v*m**j for j,v in enumerate(coeffs))
        expression=m/(1-m)-4/(1-m)**4*(1+1/(4-m))*U-Q(1,9)
        check(18*(1-m)**4*(4-m)*expression==polynomial,("N1",h))
        check((9+2*h)**6*polynomial==sum(v*h**j for j,v in enumerate(positive)),("N2",h))
    out["N_polynomial"]=list(positive)


def transpose(a):
    return list(map(list,zip(*a)))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def fro(a,b):
    return sum(dot(x,y) for x,y in zip(a,b))


def mul(a,b):
    bt=transpose(b)
    return [[dot(u,v) for v in bt] for u in a]


def subtract(a,b,h=1):
    return [[x-h*y for x,y in zip(u,v)] for u,v in zip(a,b)]


def proj(y,r):
    n=len(y)
    base=[]
    candidates=transpose(y)+[[Q(int(i==j)) for j in range(n)] for i in range(n)]
    for v in candidates:
        for q in base:
            k=dot(q,v)/dot(q,q)
            v=[x-k*z for x,z in zip(v,q)]
        if any(v):
            base.append(v)
        if len(base)==r:
            break
    return [[sum(v[i]*v[j]/dot(v,v) for v in base) for j in range(n)] for i in range(n)]


def test_projection(stats,orig,z,r):
    n=len(z)
    Z=[[Q(u*v,dot(z,z)) for v in z] for u in z]
    Y=[[Z[i][j]*orig[i][j] for j in range(n)] for i in range(n)]
    P=proj(Y,r)
    check(mul(P,Y)==Y and mul(P,P)==P,("projection",n,r))
    u=fro(P,Z)
    M=subtract(mul(P,Z),P,u/r)
    a2=fro(subtract(Y,transpose(Y)),subtract(Y,transpose(Y)))/2
    b2=u*(1-u)
    p=fro(Y,Z)
    soft=p-fro(Y,Y)
    delta=1-Q(1,r)-p-soft
    E=subtract(Y,M)
    check(delta==(1-Q(2,r))*b2+(1-Q(1,r))*(1-u)**2+fro(E,E),("identity",n,r))
    B=mul(Y,P)
    C=subtract(Y,B)
    v2=fro(C,C)
    check(a2==v2+fro(subtract(B,transpose(B)),subtract(B,transpose(B)))/2,("skew",n,r))
    alpha=1-Q(1,r)
    c=Q(r-2,2*r-2)
    cross=fro(C,M)
    check(cross**2<=v2*b2,("reverse triangle",n,r))
    refined=alpha*(1-u)**2+c*a2+(Q(1,2)-c)*(a2-v2)+2*alpha*b2-2*cross+v2/(2*alpha)
    check(delta>=refined>=c*a2 and (not a2 or delta>c*a2),("bound",n,r))
    stats["projection"]+=1
    stats["asymmetric"]+=int(a2>0)
    stats["soft"]+=int(soft>0)
    stats["nontrivial_P"]+=int(u<1)


def projection_cases(out):
    rng=random.Random(1703)
    stats=Counter()
    for r in range(2,7):
        for trial in range(16):
            n=r+2
            # Exactly r potentially nonzero rows guarantees rank <=r.
            z=[rng.randint(1,4) for _ in range(n)]
            if trial%5==0:
                z[0]=0
            denominator=1 if trial%2 else 4
            A=[[Q(rng.randint(0,denominator),denominator) if i<r and i!=j else Q(0)
                for j in range(n)] for i in range(n)]
            test_projection(stats,A,z,r)
    out["blocks"]=dict(stats)


def witnesses(out):
    from search import rank
    checks=Counter()
    for r in range(2,21):
        mat=[[int(i!=j and j<r) for j in range(r+1)] for i in range(r+1)]
        check(rank(mat)==r,("source rank",r))
        for q in (1,2,5,100):
            w=[q]*r+[1]
            T,U=counts(mat,w)
            result=(T-Q(sum(w)**2,r))/U
            check(result==Q(r-2,r)+Q(r-1,r*r*q),("source",r,q,result))
            checks["source"]+=1
        if r<3:
            continue
        v=r+1
        mat=[[int(i!=j and not(i<4 and j==(i+1)%4)) for j in range(v)] for i in range(v)]
        check(rank(mat)==r,("extension rank",r))
        w=[3]*4+[4]*(r-3)
        T,U=counts(mat,w)
        check((T-Q(sum(w)**2,r))/U==Q(2,3),("extension",r,T,U))
        checks["one_cycle"]+=1
    for k in range(1,11):
        n=4*k
        mat=[[int(i!=j and j!=4*(i//4)+(i+1)%4) for j in range(n)] for i in range(n)]
        T,U=counts(mat,[1]*n)
        check(rank(mat)==3*k and T==8*k and U==4*k,("cycles",k))
        checks["cycles"]+=1
    out["witness"]=dict(checks)


def counts(a,w):
    T=sum(w[i]*w[j]*(1-a[i][j]) for i in range(len(w)) for j in range(len(w)))
    U=sum(w[i]*w[j] for i in range(len(w)) for j in range(i) if a[i][j]!=a[j][i])
    return T,U


def enumerate_checks(out):
    item={}
    for name in ("search","r5","d5"):
        data=json.loads(Path(__file__).with_name(name+".json").read_text(encoding="utf-8"))
        check(data[-1]["unlabeled"]==0,name)
        for i,row in enumerate(data):
            check(row["n"]==i+2 and row["extensions"]==3**(i+1)*(data[i-1]["unlabeled"] if i else 1),name)
            check(row.get("non_pd",0)==row.get("violations",0)==0,name)
            if name!="d5":
                check(row.get("asymmetric_equal",0)==0,name)
        item[name]=dict(extensions=sum(r["extensions"] for r in data),graphs=sum(r["unlabeled"] for r in data))
    out["enumerations"]=item


if __name__=="__main__":
    import psutil
    psutil.Process().cpu_affinity([18])
    import argparse
    from search import compare_or_save
    parser=argparse.ArgumentParser()
    parser.add_argument('--save',action='store_true',help='Create a missing receipt without overwriting any files.')
    args=parser.parse_args()
    result={}
    proof_constants(result)
    projection_cases(result)
    witnesses(result)
    enumerate_checks(result)
    text=json.dumps(result,indent=2,sort_keys=True)
    compare_or_save(Path(__file__).with_suffix(".json"),text+"\n",args.save)
    print(text)
