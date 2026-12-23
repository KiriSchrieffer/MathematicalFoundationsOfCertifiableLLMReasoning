"""Appendices F–H. Construct all 100 candidate masks, prior to independent checking."""
import ctypes as ct
from functools import cache,reduce
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,os,time,subprocess
import numpy as np
from proofs.cubic import paths

QK=('exact_EQKE+max_diff_exact','max_diff_exact','svd','max_diff','mean+max_diff',
    'max_diff_subproduct','mean+max_diff_subproduct','max_diff_subproduct_recursive',
    'mean+max_diff_subproduct_recursive','mean_recursive+max_diff_subproduct_recursive')
EU=('max_diff_exact','global_max_diff_exact','mean_query+max_diff','svd_query+max_diff','max_diff')
ATTN=('mean_query+diff','drop_average_query_per_output_logit_reasoning')
def camel(s):
    return ''.join(a.capitalize() for a in s.replace('+','_').split('_'))
def label(q,e,a):
    return f'EUPU{camel(e)}Attn{camel(a)}AttnErr{camel(q)}'
names=[label(q,e,a) for q in QK for e in EU for a in ATTN]

def peel(mat,vec=None):
    if vec is None: vec=np.linalg.svd(mat,full_matrices=False)[0][:,0]
    return mat-np.outer(vec,vec@mat)
def prod(mats): return reduce(np.matmul,mats)
def rowgap(x): return np.ptp(x,axis=-1)
def row_bound(mats,mean=False,recurse=False,nested=False):
    if len(mats)==1: return rowgap(mats[0])
    vals=[]
    for i in range(1,2 if recurse else len(mats)):
        a=prod(mats[:i])
        shift=a.mean(0) if mean else np.zeros(a.shape[1])
        err=rowgap(prod([shift,*mats[i:]])) if mean else 0
        b=row_bound(mats[i:],nested,True,nested) if recurse else rowgap(prod(mats[i:]))
        vals.append(err+abs(a-shift)@b)
    return np.min(vals,axis=0)
def decompose(w):
    e,p,q,k,v,o,u=(w[t] for t in 'EPQKVOU')
    x,y=e+p[-1],e+p.mean(0)
    s=x@q@k.T@y.T
    l,sigma,r=np.linalg.svd(s,full_matrices=False)
    # The local version of FactoredMatrix folds left when rdim == mdim.
    b=[peel(x@q@k.T,l[:,0]),peel(y,r[0]).T]
    h=[peel(peel(x,l[:,0])),peel(q),peel(k).T,peel(peel(y,r[0])).T]
    rank1=s-prod(b)
    assert np.max(abs(rank1-np.outer(l[:,0]*sigma[0],r[0])))<1e-9
    mats=[s,rank1,s-prod(h)]
    params=[]
    for i,kind in enumerate(QK):
        idx=0 if i==0 else 1 if i<=4 else 2
        actual=rowgap(s-mats[idx])
        if i<=1: err=actual
        elif i==2: err=np.full(len(e),np.sqrt(2)*sigma[1])
        else: err=row_bound(b if idx==1 else h,kind.startswith('mean'),i>=7,i==9)
        assert np.all(err+1e-9>=actual)
        params.append((mats[idx],err,actual))
    return params
def direction(y,u):
    a=np.linalg.svd(y@u,full_matrices=False)[0][:,0]@y
    norm=lambda mat:np.linalg.norm(mat@u,axis=1).mean()
    return -a if norm(y-a)>norm(y+a) else a

def inputs(w,center_search=True):
    e,p,u=w['E'],w['P'],w['U']
    s,b,d,h,j=paths(w)
    scale=np.sqrt(e.shape[1])
    pos=np.sort(np.exp((b[:,:-1]-b[:, -1:])/scale),axis=1)
    # Seed 123 shared_proof_search contains centered OV paths, whereas
    # the verification functions recompute raw EVOU and PVOU from weights.
    offset=j.mean(0) if center_search else np.zeros(len(e))
    hh=np.stack([h+offset,h])
    jj=np.stack([j-offset,j])
    right=hh-np.diagonal(hh,axis1=1,axis2=2)[:,:,None]
    wrong=np.maximum.accumulate(rowgap(hh),axis=1)
    pv=(jj[:,:,None,:]-jj[:,:,:,None]).max(1)
    constant=(pv[1]+right[1]+d-d.diagonal()[:,None])
    np.fill_diagonal(constant,-np.inf)
    y=e+p.mean(0)
    vec=direction(y,u)
    bases=[]; extras=[]; actuals=[]
    for stage,x in enumerate((y,e+p[-1])):
        for i in range(5):
            shift=x.mean(0) if i==2 else vec if i==3 else np.zeros(e.shape[1])
            eu=shift@u
            true=rowgap((x-shift)@u)
            if i==0: eps=true
            elif i==1: eps=np.full(len(e),np.ptp(x@u))
            else: eps=abs(x-shift)@rowgap(u)
            assert np.all(true<=eps+1e-9)
            bases.append(eu[None,:]-eu[:,None]+pv[stage])
            extras.append(eps)
            actuals.append(true)
    return [np.ascontiguousarray(x,float) for x in (pos,right,wrong,bases,extras,constant.max(1))],np.array(actuals),scale

@cache
def kernel():
    src=Path(__file__).with_suffix('.cpp').resolve()
    flags=['-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-shared']
    flags+=['-static'] if os.name=='nt' else ['-fPIC']
    key=hashlib.sha256(src.read_bytes()+repr(flags).encode()).hexdigest()[:16]
    lib=src.with_name('gap_'+key+('.dll' if os.name=='nt' else '.so'))
    if not lib.exists():
        subprocess.run(['g++',*flags,str(src),'-o',str(lib)],check=True)
    fn=ct.CDLL(str(lib)).prove
    number=np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    byte=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
    fn.argtypes=[ct.c_int,ct.c_int,ct.c_double]+[number]*8+[byte,byte,number]
    fn.restype=None
    return fn

def run(w,center_search=True):
    fn=kernel()
    start=time.perf_counter()
    v,k=len(w['E']),len(w['P'])
    assert 1<k<256 and 1<v<=128 and all(a.dtype==float for a in w.values())
    params=decompose(w)
    arrays,actuals,scale=inputs(w,center_search)
    assert all(np.isfinite(x).all() for x in arrays)
    gaps=np.ones((100,v,v,k),np.uint8)
    accepted=np.zeros_like(gaps)
    times=np.zeros((10,2))
    def worker(i):
        s,err,_=params[i]
        assert np.isfinite(err).all() and np.isfinite(s).all()
        fn(v,k,scale,np.ascontiguousarray(s),np.ascontiguousarray(err),*arrays,
           gaps[i*10:i*10+10],accepted[i*10:i*10+10],times[i])
    pre=time.perf_counter()
    with ThreadPoolExecutor(10) as pool: list(pool.map(worker,range(10)))
    return gaps,accepted,dict(setup_s=pre-start,wall_s=time.perf_counter()-start,
        per_qk_search_verify_s=times.tolist(),qk_err=[[float(b.max()),float(a.max())] for _,b,a in params],
        eu_err=np.stack([arrays[4][5:].max(1),actuals[5:].max(1)],axis=1).tolist())
