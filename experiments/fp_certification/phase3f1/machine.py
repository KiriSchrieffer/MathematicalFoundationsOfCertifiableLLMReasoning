"""Bridge for the new MPFR-assisted dense reference."""
from .base import compile_cpp,source,need,E
import ctypes as ct
import io,os,tempfile
from contextlib import contextmanager
import numpy as np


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


def weights(shape,seed):
    path=E/f"results/confirm_v1/training/{shape}/{seed}/model.npz"
    with np.load(io.BytesIO(source(path)),allow_pickle=False) as z:
        need(set(z.files)==set("EPQKVOU"),"weights")
        return {k:z[k] for k in z.files}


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
    def sign(self,x,y,m,prices):
        need(x.shape==(len(y),self.k) and y.shape[1:]==(self.v,) and
             prices.shape==(self.k,self.v,2,self.v),"pair table")
        need(max(abs(int(prices.min())),abs(int(prices.max())))*self.k<1<<62,"integer additions")
        z=np.empty(len(x),np.int8)
        need(self.lib.signs(self.k,self.v,m,len(x),x,prices,y,z)==0,"signed direction inconsistent")
        return z
