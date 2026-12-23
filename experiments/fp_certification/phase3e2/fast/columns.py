"""Cheaper outer approximation: apply the two-output triangle bound by columns."""
import ctypes as ct
import numpy as np
from .. import accelerated as ac
from ..scale import engine as sc
from ...phase3c.checker import ONE,require


def pack(f):
    k,v,d=f.k,f.v,f.d
    vo,z=sum(f.vo,[]),sum(f.z,[])
    u=list(zip(*f.columns,strict=True))
    tr,tu=ac._trim(f.r,127),ac._trim(u,127)
    to=min(ac._trim(vo,276),ac._trim(z,276))
    r,u,vo,z=[ac._trimmed(a,b) for a,b in ((f.r,tr),(u,tu),(vo,to),(z,to))]
    m=max(ac._max(vo),ac._max(z))
    if not (ac._max(r)<1<<62 and ac._max(u)<1<<62 and m<1<<125 and
            2*d*max(m,ac._max(r))*ac._max(u)<1<<126 and
            0<=254-tr-tu<127 and 0<=403-to-tu<127):
        return None
    scale=f.coeff[0]*ONE**2
    require(scale>0 and scale&(scale-1)==0 and len(f.coeff)==7+2*d,"projection")
    low=[format(v,"x").encode("ascii") for v in f.coeff]
    coeff=(ct.c_char_p*len(low))(*low)
    return k,v,d,np.asarray(r,np.int64),np.asarray(u,np.int64),ac._pack(vo),ac._pack(z),tr,tu,to,scale.bit_length()-1-44,coeff


def columns(lib,f):
    args=pack(f)
    if args is None:return scalar(f)
    a=np.empty((f.v,f.v,3),np.int64)
    b=np.empty((f.k,f.v,f.v,3),np.int64)
    code=lib.column_project(*args,a,b)
    require(code==0,f"column projection error {code}")
    return a,b


def scalar(f):
    k,v,d=f.k,f.v,f.d
    r=np.array(f.r,object)
    y=np.array(f.vo,object).reshape(k*v,d)
    z=np.array(f.z,object).reshape(k*v,d)
    u=np.asarray(f.columns,object).T
    c=f.coeff
    a=r@u
    b=y@u
    length=(c[0]*ONE**2).bit_length()-1-44
    bias=np.asarray([c[i+7]+c[i+7+d] for i in range(d)],object)
    ca=(c[1]+c[2])*(abs(r)@abs(u))+bias@abs(u)
    eb=(c[5]+c[6])*(z@abs(u))
    return (np.asarray(np.stack((a>>254,(-a)>>254,-((-(2*ca+c[3]))>>(length+1))),axis=2),np.int64),
            np.asarray(np.stack((b>>403,(-b)>>403,-((-eb)>>length)),axis=2),np.int64).reshape(k,v,v,3))


def expand(pair):
    a,b=pair
    for data in pair:
        require(-128*sc.Q<=data.min()<=data.max()<=128*sc.Q and
                0<=data[...,2].min()<=data[...,2].max()<=sc.Q,"column range")
    target=b.transpose(2,0,1,3)
    return (a[:,:,None,0]+a[:,None,:,1],
            target[:,:,:,None,0]+b[None,:,:,:,1],
            a[:,:,None,2]+a[:,None,:,2],
            target[:,:,:,None,2]+b[None,:,:,:,2])
