"""Archived S1 witness replay from raw bit strings. No prior S1 code and no F0."""
import os
for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"
import ctypes as ct
import argparse,gzip,json,tempfile
from collections import Counter
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from math import ceil
import psutil
from .machine import machine,Front,weights,np,dimensions
from .base import compile_cpp,source,E,records,need,receipt,sha
from .s1 import A,Q,unit,tiny,grid,packed,common,Exact

NAMES=("roots_including_n0","rank_flags","strict_single","strict_pair","failed_ranks")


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
    Vo=V@O
    Z=abs(V)@abs(O)
    mags=max(int(Z.max()),int(abs(R).max()))
    need(max(abs(U).max(),abs(R).max())<1<<61 and mags<1<<124 and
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
    need(0<=exps.min() and max(exps[:2])<127,"coefficient shifts")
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


def one(lib,raw,base,inspect=None):
    seed=int(base["seed"])
    size=base["shape"]
    k,v=map(int,size.split("-"))
    W=weights(size,seed)
    anchor=E/f"results/confirm_v1/proof/{size}/{seed}/orders"
    meta=json.loads(source(anchor/"seal.json"))
    need(meta["header"]["weights"]==base["weights"] and
         meta["header"]["source"]==sha(source(E/f"results/confirm_v1/training/{size}/{seed}/model.npz")),
         "raw binding")
    front=Front(raw,W,0)
    a,b,exps=tables(lib,front)
    check_row(front,v-1,a,b)
    cert=sha256()
    sig=sha256()
    facts=np.zeros(5,np.uint64)
    grid0=grid_table()
    I=interval(k)
    values=[]
    for q in range(v):
        f=front if q==0 else Front(raw,W,q)
        need(np.array_equal(f.V,front.V),"shared value")
        codes,scale=packed(f.s)
        e=power(scale)
        need(5<=e<=58 and max(abs(codes).flat)<1<<62,"score gap")
        values.append(e)
        packet=gzip.decompress(source(anchor/f"q{q}.gz"))
        cert.update(packet)
        proof=np.frombuffer(packet,"<i2").reshape(v,k,v,7)
        masks=np.zeros((v,k,v+1,2),np.uint64)
        status=lib.panel(k,v,q,e,np.asarray(codes,np.int64),grid0,I,a,b,proof,masks,facts)
        need(status==0,("upper or lower sign discrepancy",seed,q,status))
        if v==64:need(not masks[...,1].any(),"mask range")
        sig.update(np.ascontiguousarray(masks[...,0] if v==64 else masks,dtype="<u8").tobytes())
        if inspect is not None:inspect(q,proof,masks)
    need(cert.hexdigest()==base["order"]==meta["content"] and sig.hexdigest()==base["outer_mask"],
         ("hash mismatch",seed,cert.hexdigest(),sig.hexdigest()))
    stats=dict(zip(NAMES,facts.tolist(),strict=True))
    need(stats["roots_including_n0"]==int(base["roots"])+int(base["n0"]) and
         stats["strict_single"]==int(base["upper_bad_pure"]) and
         stats["strict_pair"]==int(base["upper_bad_cross"]),"witness census")
    return dict(seed=seed,shape=size,stats=stats,order_sha=cert.hexdigest(),negative_sha=sig.hexdigest(),
                score_bits=[min(values),max(values)],shifts=exps)


def worker(args):
    group,index=args
    proc=psutil.Process()
    cpus=proc.cpu_affinity()
    proc.cpu_affinity([cpus[index%len(cpus)]])
    result=[]
    with machine() as dense,checker() as chk:
        for row in group:
            report=one(chk,dense,row)
            print(report["seed"],"passed",flush=True)
            result.append(report)
    return result


def run(save,workers,sample):
    cases=records("bracket/models.csv")
    if sample:cases=[x for x in cases if int(x["seed"]) in sample]
    need(cases and not (save and sample),"no partial receipts")
    if workers==1:result=worker((cases,0))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            packets=pool.map(worker,[(cases[i::workers],i*2) for i in range(workers)])
            result=[r for p in packets for r in p]
    result.sort(key=lambda r:r["seed"])
    stats=sum((Counter(r["stats"]) for r in result),Counter())
    if not sample:
        need(len(result)==208 and len({r["seed"] for r in result})==208,"cohort")
        receipt("panel.json",dict(summary=dict(stats),models=result),save)
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=range(1,9),default=4)
    parser.add_argument("--sample",nargs="+",type=int)
    parser.add_argument("--save",action="store_true")
    o=parser.parse_args()
    run(o.save,o.workers,o.sample)
