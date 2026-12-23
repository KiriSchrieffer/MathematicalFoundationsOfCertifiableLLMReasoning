"""Every m,s in the stated fixed-point template family. Dense graph + independent S1."""
from collections import Counter
from math import isqrt,ceil
from hashlib import sha256
from .machine import machine,Front,np
from .s1 import Exact,A,Q,tiny,enclosure
from .base import need,receipt
import sys


def instance(m,s):
    d=4
    while d<m+2:d*=4
    v=m+1
    I=np.eye(d,dtype=np.float32)
    E=I[:v].copy()
    P=np.zeros((3,d),np.float32)
    P[0,v]=1
    query=np.zeros_like(I)
    key=query.copy()
    query[m,0]=isqrt(d)
    key[:s,0]=1
    U=np.zeros((d,v),np.float32)
    U[:m,:m]=-6
    U[v,:m]=3
    for j in range(s):U[j,j]=U[j+s,j]=-2
    return dict(E=E,P=P,Q=query,K=key,V=I,O=I.copy(),U=U)


def direct(m,s,d):
    # Independent sparse closed-form costs. Only the signal and two values
    # z=2,6 matter. The residual column has zero signed coefficient.
    gamma=A**d-1
    tau=d*A**(d-1)*tiny
    E=A**(2*d+5)-1
    def constant(H):
        return A*(tau+A**d*tiny*(A**3*H+3*A**2))
    losses={int(z):ceil(Q*((1+gamma)*(constant(3)*int(z)+constant(1)*3)+2*tau))
             for z in (6*m-8,6*m)}
    need(set(losses.values())=={1},"one grid tick in C")
    low,high=enclosure(1,1)
    v=m+1
    p=np.zeros((3,v,2,v),np.int64)
    for i in range(3):
        for x in (range(v) if i<2 else [m]):
            left,right=(Q,Q) if x<s else (low,high)
            for z in (6,2):
                h=z if x<m else 0
                damage=ceil(Q*E*(h+3*(i==0)))
                signal=(h-3*(i==0))*Q
                if z==2:
                    if x>=2*s:continue
                    c=slice(x%s,x%s+1)
                else:c=slice(m)
                for k,sign in enumerate((1,-1)):
                    t=sign*signal-2-damage
                    p[i,x,k,c]=t*(left if t>=0 else right)//Q
    return p


def run(save):
    stats=Counter()
    grouped={}
    worst=100
    debit=2*1+ceil(9*Q*(A**133-1))+2
    need(debit==1255150414 and 6*Q//25-3*debit==4218359199417,"analytic constants")
    need(25*enclosure(1,1)[0]>=9*Q and 50*enclosure(1,1)[1]<=19*Q,"gap")
    fingerprint=sha256()
    with machine() as lib:
        mpfr=lib.version()
        for m in range(2,63):
            for s in range(1,m//2+1):
                x=np.array([(a,b,m) for a in range(m) for b in range(m)],np.uint8)
                f=Front(lib,instance(m,s),m)
                need((f.s[:, :s]==1).all() and (f.s[:,s:]==0).all(),"score contract")
                y=f.run(x)
                need((y[:,m]==0).all() and (y[:,:m]!=0).all(),"ties in template")
                err=(x[:,0]<s)&(x[:,1]==x[:,0]+s)
                rows,cols=np.nonzero(y[:,:m]>0)
                need(np.array_equal(rows,np.flatnonzero(err)) and np.array_equal(cols,x[err,0]),"target sign")
                worst=min(worst,float(abs(y[:,:m]).min()))
                expert=Exact(f).prices(m)
                simple=direct(m,s,f.d)
                need(np.array_equal(expert,simple),"template reduction")
                signed=f.sign(x,y,m,expert)
                need(np.array_equal(signed,1-2*err.astype(np.int8)),"template S1")
                fingerprint.update(y.tobytes())
                fingerprint.update(expert.tobytes())
                stats["models"]+=1
                stats["words"]+=len(x)
                stats["incorrect"]+=int(err.sum())
                stats["rivals"]+=len(x)*m
                stats["one_cut_rank_preferred"]+=int(m>4*s)
                stats["one_cut_axis_preferred"]+=int(m<4*s)
                stats["one_cut_ties"]+=int(m==4*s)
                grouped[str(f.d)]=grouped.get(str(f.d),0)+1
            if m in (12,26,38,50,58,62):print(m,stats["models"],flush=True)
    need(stats["models"]==961,"legal parameter set")
    doc=dict(summary=dict(stats),by_width=grouped,mpfr=mpfr,
             min_gap_binary32=worst.hex(),transcript_sha256=fingerprint.hexdigest())
    receipt("templates.json",doc,save)
    print(doc)


if __name__=="__main__":run("--save" in sys.argv)
