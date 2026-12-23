"""Audited native front and projection. No proposal, solver, label or archive access."""
from .io import need,require
from .arithmetic import A,unit,Q,tiny,common,packed,grid,Exact
from math import ceil
from fractions import Fraction
from contextlib import contextmanager,ExitStack
from pathlib import Path
import ctypes as ct
import os,shutil,subprocess,tempfile
import numpy as np


def compile_cpp(work,name,libs=(),flags=()):
    ext=(".dll" if os.name=="nt" else ".so") if "-shared" in flags else (".exe" if os.name=="nt" else "")
    prog=Path(work)/(name+ext)
    driver=shutil.which("g++")
    require(bool(driver),"g++ required")
    cmd=[driver,"-std=c++17","-O3","-Wall","-Wextra","-Werror","-fno-fast-math","-ffp-contract=off",
         *flags,str(Path(__file__).resolve().parent/(name+".cpp")),"-o",str(prog),*libs]
    if os.name=="nt":cmd+=["-static"]
    subprocess.run(cmd,check=True)
    return str(prog)


@contextmanager
def machine():
    with tempfile.TemporaryDirectory() as d:
        extra=["-shared"]+([] if os.name=="nt" else ["-fPIC"])
        path=compile_cpp(d,"ordered",("-lmpfr","-lgmp"),extra)
        lib=ct.CDLL(path)
        i=ct.c_int
        f,x,b,s=(np.ctypeslib.ndpointer(dtype=t,flags="C_CONTIGUOUS") for t in
                 [np.float32,np.uint8,np.int64,np.int8])
        lib.front.argtypes=[i,i,i,f,i,f,f,f]
        lib.infer.argtypes=[i,i,i,f,i,i,x,f,f,f,f]
        lib.signs.argtypes=[i,i,i,i,x,b,f,s]
        lib.version.argtypes=[]
        try:yield lib
        finally:
            if os.name=="nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def dimensions(W):
    v,d=W["E"].shape
    k,d2=W["P"].shape
    need(d==d2 and W["U"].shape==(d,v) and all(W[x].shape==(d,d) for x in "QKVO"),"dimensions")
    need(all(a.dtype.str=="<f4" and np.isfinite(a).all() for a in W.values()),"raw inputs")
    return k,v,d


class Front:
    def __init__(self,lib,W,q):
        k,v,d=dimensions(W)
        self.lib,self.W,self.q=lib,W,q
        self.k,self.v,self.d=k,v,d
        self.buf=np.concatenate([W[z].ravel() for z in "EPQKVOU"])
        self.r=np.empty(d,np.float32)
        self.V=np.empty((k,v,d),np.float32)
        self.s=np.empty((k,v),np.float32)
        self.header=(k,v,d,self.buf,q)
        need(lib.front(*self.header,self.r,self.V,self.s)==0,"MPFR-assisted front")
        need(all(np.isfinite(a).all() for a in [self.r,self.V,self.s]),"front finite")
    def run(self,x):
        need(0<len(x)<=100000 and x.shape==(len(x),self.k),"word shape")
        y=np.empty((len(x),self.v),np.float32)
        need(self.lib.infer(*self.header,len(x),x,self.r,self.V,self.s,y)==0,"inference")
        need(np.isfinite(y).all(),"finite logits")
        return y
def power(n):
    need(n>0 and not n&(n-1),"dyadic denominator")
    return n.bit_length()-1


@contextmanager
def checker():
    with tempfile.TemporaryDirectory() as d:
        flags=["-shared"] if os.name=="nt" else ["-shared","-fPIC"]
        binary=compile_cpp(d,"panel",["-lgmp"],flags)
        module=ct.CDLL(binary)
        i=ct.c_int
        u,v,g,y=(np.ctypeslib.ndpointer(dtype=t,flags="C_CONTIGUOUS") for t in
                 (np.int64,np.uint64,np.int32,np.int16))
        module.project.argtypes=[i,i,u,u,u,u,g,ct.POINTER(ct.c_char_p),u,u]
        module.panel.argtypes=[i]*4+[u,v,u,u,u,y,v,v]
        module.project.restype=module.panel.restype=i
        try:yield module
        finally:
            if os.name=="nt":
                import _ctypes
                _ctypes.FreeLibrary(module._handle)


def limbs(x):
    low=x%(1<<64)
    high=x//(1<<64)
    return np.stack([np.asarray(low,dtype=np.uint64).view(np.int64),np.asarray(high,dtype=np.int64)],axis=-1)


def tables(lib,front0):
    W=front0.W
    k,v,d=dimensions(W)
    need(d==32 and k<=20 and v<=128,"panel shape")
    r=np.add(W["P"][-1],W["E"],dtype=np.float32)
    R,dr=packed(r)
    U,du=packed(W["U"])
    V,dv=packed(front0.V)
    O,do=packed(W["O"])
    # Integer or exactly zero controls may need trailing binary places
    # to materialize the Q-grid as a nonnegative right shift.
    if dr*du<Q:
        s=Q//(dr*du)
        R,dr=R*s,dr*s
    if dv*do*du<Q:
        s=Q//(dv*do*du)
        V,dv=V*s,dv*s
    Vo=V@O
    Z=abs(V)@abs(O)
    mags=max(int(Z.max()),int(abs(R).max()))
    require(max(abs(U).max(),abs(R).max())<1<<61 and mags<1<<124 and
         2*d*mags*int(abs(U).max())<1<<125,"signed projection range")
    Gamma=A**d-1
    Kappa=A**(k+d+2)-1
    tau=tiny*d*A**(d-1)
    h=abs(V).max(axis=1).sum(axis=0)
    bp=[tiny*(A**k*Fraction(j,dv)+k*A**(k-1)) for j in h]
    # Remove u*r from B_y first. The remaining bias has no query index.
    aux=[A*(tau+A**d*sum(b*abs(a) for b,a in zip(bp,col,strict=True))/do) for col in O.T]
    ca,cs=common([unit/dr,Gamma*A/dr,2*tau*du]+aux+[Gamma*u for u in aux])
    eb,es=common([Kappa,Gamma*(1+Kappa)])
    ints=ca[:2].tolist()+eb.tolist()+ca[2:].tolist()
    need(len(ints)==2*d+5,"coefficients")
    words=(ct.c_char_p*len(ints))(*(str(t).encode("ascii") for t in ints))
    exps=np.array([power(x)-44 for x in (dr*du,dv*do*du,cs*du,es*dv*do*du)],np.int32)
    require(0<=exps.min() and max(exps[:2])<127,"coefficient shifts")
    a=np.zeros((v,v,v,2),np.int64)
    b=np.zeros((v,v,k,v,2),np.int64)
    status=lib.project(k,v,np.asarray(R,np.int64),np.asarray(U,np.int64),limbs(Vo),limbs(Z),exps,words,a,b)
    need(status==0,("projection",status))
    return a,b,exps.tolist()


def check_row(front,m,a,b):
    # Compare with a different assembly using signed column differences and
    # a full query-dependent B_y. This is a second projection, not a rounding test.
    exact=Exact(front)
    x,y,c,e=exact.coefficients(m)
    for k,s in enumerate((1,-1)):
        A0=np.asarray(s*x//(exact.dr*exact.du)-c,np.int64)
        B0=np.asarray(s*y//exact.den-e,np.int64)
        A0[m]=0;B0[:,:,m]=0
        need(np.array_equal(A0,a[front.q,m,:,k]) and
             np.array_equal(B0,b[m,:,:,:m+1,k].transpose(1,2,0)),"independent projection")


def grid_table():
    return np.asarray([(a,b,power(c)) for a,b,c in grid()],np.uint64)


def interval(k):
    z=[]
    for t in range(k):
        p=k-max(t,1)
        l=(1-unit)**p*Q
        z.append([l.numerator//l.denominator,ceil(A**p*Q)])
    return np.asarray(z,np.int64)

@contextmanager
def runtime():
    with ExitStack() as stack:
        dense=stack.enter_context(machine())
        panel=stack.enter_context(checker())
        yield dense,panel


class Model:
    """All arrays passed to native routines have checked, fixed allocation shapes."""
    def __init__(self,w,rt):
        self.w=w
        self.dense,self.panel=rt
        self.k,self.v,self.d=w.shape
        self.full=(self.v>=64)
        self.first=Front(self.dense,w.arrays,0)
        if self.full:
            self.pa,self.pb,_=tables(self.panel,self.first)
            check_row(self.first,self.v-1,self.pa,self.pb)
            self.interval=interval(self.k)
            self.grid=grid_table()

    def front(self,q):
        f=self.first if q==0 else Front(self.dense,self.w.arrays,q)
        need(np.array_equal(f.V,self.first.V),"varying values across queries")
        return f

    def verify(self,q,f,proof):
        k,v=self.k,self.v
        need(self.full and proof.shape==(v,k,v,7) and proof.dtype==np.int16,"native input size")
        encoded,den=packed(f.s)
        exponent=power(den)
        if exponent<5:
            encoded=encoded*(1<<(5-exponent))
            exponent=5
        require(5<=exponent<=58 and max(abs(encoded).flat)<1<<62,"uncovered score representation")
        out=np.zeros((v,k,v+1,2),np.uint64)
        stats=np.zeros(5,np.uint64)
        status=self.panel.panel(k,v,q,exponent,np.asarray(encoded,np.int64),self.grid,self.interval,
                        self.pa,self.pb,proof,out,stats)
        need(status==0,"positive rank assertion conflicts with signed S1")
        return out

    def prices(self,f,m):
        """Use direct uncompressed signed dot products for recovery and witnesses."""
        return Exact(f).prices(m)
