"""Secondary mechanism audit, called only on a sealed model, never in tree search.

We reuse frozen Phase 3D Group/solve with the same outward 44-bit rounding.
For R, solve<1> leaves *unpenalized* real lower edges in edge.signal. Every
positive lower edge-path sum proves the real numerator sign: dividing by
the fixed positive branch normalization cannot change it. Nonpositive sums
only propose a witness. Its real upper numerator and membership are checked
independently in Python; ambiguity falls back to the original interval DP.
"""
import atexit
from base64 import b64decode, b64encode
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import zlib

import numpy as np

from ..phase3c import arithmetic as fp
from ..phase3c.checker import require, validate
from ..phase3d import coeff, engine, real, real_dp, real_refine, tables
from ..phase3d2 import rebuild
from . import truth

LIBRARY = None
PARTS = ("in","out","full","refine")
SCRATCH = r"""
#include "compare.cpp"

// First pass collects only those (q,maximum,slot) entries that can occur.
// The evaluation pass checks that every required entry has been enclosed.
API int suite(const I** tables,const I* groups,int count,uint8_t *mark,int prepare,I* output){
    Data d(tables);
    std::vector<Path> paths;
    Row rows[K];
    for(int k=0;k<count;k++){
        Group g(d,groups+7*k);
        I *res=output+k*(5+4*V);
        res[0]=res[1]=0;
        res[2]=INF;res[3]=res[4]=-1;
        std::fill(res+5,res+5+4*V,INF);
        bool pivots[N]={};
        int begin=g.pivots(pivots);
        for(int rank=begin;rank<N;rank++){
            if(!pivots[rank] || !g.make(d,rank,rows,paths))continue;
            ++res[1];
            for(auto& path:paths)res[0]+=path.count;
            for(int i=0;i<K;i++){
                Row& row=rows[i];
                for(int e=0;e<row.used;e++){
                    if(!row.edges[e].live)continue;
                    for(int p=row.edges[e].first;p!=-1;p=row.slots[p].next){
                        int t=i==3? N-1 : i*V+row.slots[p].token;
                        uint8_t &stamp=mark[(g.q*N+rank)*N+t];
                        if(prepare)stamp=1;
                        else if(stamp!=2)return 1;
                    }
                }
            }
            if(prepare)continue;
            solve<1>(d,g,rows,paths,res+5);
            // Find the minimum real lower bound over this branch. Each valid
            // path chooses an entire sequence of transition types, so the
            // token-wise minimum for a fixed rival is jointly attainable.
            for(auto& path:paths){
                for(int j=0;j<V;j++){
                    if(j==g.m)continue;
                    I lo=0;
                    for(int i=0;i<K;i++)lo+=rows[i].edges[path.idx[i]].signal[j];
                    if(lo>=res[2])continue;
                    res[2]=lo;
                    if(lo>0)continue;
                    int id=0;
                    for(int i=0;i<K;i++){
                        Row& row=rows[i];
                        const Edge& e=row.edges[path.idx[i]];
                        int chosen=-1;
                        for(int p=e.first;p!=-1;p=row.slots[p].next){
                            const Slot& slot=row.slots[p];
                            const I* r=d.real+((g.q*K+i)*V+slot.token)*V;
                            if(lower(r[g.m]-r[j]-1,slot.w)==e.signal[j]){
                                chosen=slot.token;
                                break;
                            }
                        }
                        if(chosen<0)return 2;
                        id=id*V+chosen;
                    }
                    res[3]=id;res[4]=j;
                }
            }
            solve<2>(d,g,rows,paths,res+5+V);
            solve<3>(d,g,rows,paths,res+5+2*V);
            solve<4>(d,g,rows,paths,res+5+3*V);
        }
        for(int m=0;m<4;m++)res[5+V*m+g.m]=0;
        if(res[0]==0 || res[1]==0 || (!prepare && res[2]==INF))return 3;
    }
    return 0;
}
"""


def _lib():
    global LIBRARY
    if LIBRARY is None:
        tmp=TemporaryDirectory()
        cc=shutil.which(os.environ.get("CXX","g++"))
        require(bool(cc),"missing g++")
        win=os.name=="nt"
        dst=Path(tmp.name)/("mechanism.dll" if win else "mechanism.so")
        flags=engine.FLAGS+(["-static"] if win else ["-fPIC"])
        subprocess.run([cc,*flags,"-I",str(engine.HERE),"-x","c++","-","-o",str(dst)],
                       input=SCRATCH.encode("ascii"),check=True)
        lib=ct.CDLL(str(dst))
        array=np.ctypeslib.ndpointer(dtype=np.int64,ndim=2,flags="C_CONTIGUOUS")
        mask=np.ctypeslib.ndpointer(dtype=np.uint8,ndim=3,flags="C_CONTIGUOUS")
        lib.suite.argtypes=[ct.POINTER(ct.c_void_p),array,ct.c_int,mask,ct.c_int,array]
        lib.suite.restype=ct.c_int

        def close():
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
            tmp.cleanup()
        atexit.register(close)
        if truth._LIB is None:
            truth._LIB=truth._build()
        LIBRARY=lib,dict(flags=flags,mpfr=truth._LIB[1]["mpfr"],
                         compiler=subprocess.check_output([cc,"--version"],text=True).splitlines()[0])
    return LIBRARY


def _layout(mask):
    inside,refined=rebuild._partition(mask)
    selected={g[:3]:g[3] for g in inside}
    outside,full=[],[]
    for q in range(64):
        for m in range(q,64):
            for n in range(4-(q<m)):
                if not m and n:
                    continue
                key=q,m,n
                low=selected.get(key,[])
                full.append((*key,list(range(m)) if n else [],0,-1,-1))
                if (n and len(low)<m) or (not n and key not in selected):
                    outside.append((*key,low,int(n>0),-1,-1))
    return dict(zip(PARTS,(inside,outside,full,refined),strict=True))


def _prepare(w,rows,lib):
    check=coeff.coefficients(w,tables.BITS)
    checkpoints=real.tables(w)
    nums, _, logits, shift=checkpoints
    ticks=np.asarray(logits,dtype=object)
    ticks=ticks>>(shift-44) if shift>=44 else ticks<<(44-shift)
    check["real"]=np.ascontiguousarray(ticks,dtype=np.int64)
    del ticks
    for name in ("real","a","b","acol","bcol"):
        require(-128*tables.Q<=check[name].min() and check[name].max()<=128*tables.Q,"unsupported signal")
    for name in ("C","E","Ccol","Ecol"):
        require(0<=check[name].min() and check[name].max()<=tables.Q,"unsupported error")
    evaluator=rebuild._Evaluator(lib,check,rows)
    evaluator.tables[2]=check["real"]
    evaluator.ptrs=(ct.c_void_p*len(evaluator.tables))(*(x.ctypes.data for x in evaluator.tables))
    result=np.empty((len(rows),5+4*64),np.int64)
    def compute(prepare):
        status=lib.suite(evaluator.ptrs,evaluator.groups,len(rows),evaluator.ready,prepare,result)
        require(not status and np.array_equal(result[:,0],evaluator.expected),"mechanism partition mismatch")
    compute(1)
    total=int(evaluator.ready.sum())
    # Sparse MPFR evaluation. Scale conversion of rounded binary32 table
    # values is exact in binary64, with floor/ceil in the integer grid.
    for q in range(64):
        s=evaluator.scores[q]
        unique=evaluator.unique[q]
        weights=[x for layer in nums[q][:3] for x in layer]+[nums[q][-1][q]]
        denominator=[None]*len(unique)
        for i,r in enumerate(evaluator.tables[0][q].tolist()):
            if denominator[r] is None:
                denominator[r]=weights[i][0]
        m,t=np.nonzero(evaluator.ready[q])
        if not len(m):
            continue
        args=[]
        wr=[]
        for rank,slot in zip(m.tolist(),t.tolist(),strict=True):
            den=denominator[rank]
            require(den>0,"zero real scaling lower bound")
            args.append(fp.rn(s[slot]-unique[rank]))
            lo,hi=weights[slot]
            wr.append(((lo<<44)//den,-((-hi<<44)//den)))
        inputs=truth.f0.as_f32(args)
        output=np.empty_like(inputs)
        require(truth._LIB[0].exponents(len(inputs),inputs,output)==0,"MPFR exponential failure")
        ticks=output.astype(np.float64)*tables.Q
        require(np.all((0<=ticks)&(ticks<=tables.Q)),"invalid exponential")
        evaluator.bounds[q,m,t,0]=np.floor(ticks).astype(np.int64)
        evaluator.bounds[q,m,t,1]=np.ceil(ticks).astype(np.int64)
        evaluator.bounds[q,m,t,2:]=wr
        evaluator.ready[q,m,t]=2
    require(evaluator.bounds.max()<=2*tables.Q and evaluator.bounds.min()>=0,"scaled interval overflow")
    started=perf_counter()
    compute(0)
    return result,checkpoints,total,perf_counter()-started


def _member(g,x):
    q,m,n,S,mode,cut,pattern=g
    low=[t for t in x[:-1] if t<m]
    return (q==x[-1] and m==max(x) and len(low)==n and
            bool(mode)==any(t not in S for t in low) and
            (cut<0 or max(low)==cut) and
            (pattern<0 or sum((t<m)<<i for i,t in enumerate(x[:-1]))==pattern))


def _upper(table,x,j):
    nums,_,logits,_=table
    m,q=max(x),x[-1]
    v=0
    for i,t in enumerate(x):
        h=nums[q][i][t]
        y=logits[q][i][t]
        diff=y[m]-y[j]
        v+=diff*h[int(diff>=0)]
    return v


def witnesses(partition):
    """Read rows [zero-based group index, C-order ID, competitor, precision bits]."""
    return np.frombuffer(zlib.decompress(b64decode(partition["witnesses"])),dtype="<u4").reshape(-1,4)


def _real(w,reference,name,rows,signs):
    flags=np.ones(len(rows),np.int8)
    negative=[]
    fallbacks=0
    for i in np.flatnonzero(signs[:,2]<=0).tolist():
        group=rows[i]
        number,j=map(int,signs[i,3:5])
        x=tuple(map(int,np.unravel_index(number,(64,)*4)))
        require(_member(group,x) and 0<=j<64 and j!=max(x),"invalid real witness")
        bits=128
        if _upper(reference[128],x,j)>0:
            fallbacks+=1
            for bits in real_dp.PRECISIONS:
                if bits not in reference:
                    reference[bits]=real.tables(w,bits)
                fn=real_refine.bound if name=="refine" else real_dp.bound
                lo,hi,hit=fn(reference[bits],group if name=="refine" else group[:5])
                if lo>0:
                    break
                if hi<=0:
                    x,j=hit
                    require(_member(group,x) and _upper(reference[bits],x,j)==hi,"R witness replay")
                    number=int(np.ravel_multi_index(x,(64,)*4))
                    break
            else:
                flags[i]=0
                continue
            if lo>0:
                continue
        flags[i]=-1
        negative.append((i,number,j,bits))
    evidence=b64encode(zlib.compress(np.asarray(negative,dtype="<u4").tobytes())).decode("ascii")
    return flags,evidence,fallbacks


def _census(ids,mask):
    ids=np.asarray(ids)
    require(ids.ndim==1 and ids.dtype.kind in "iu" and np.all((0<=ids)&(ids<64**4)) and
            np.all(ids[1:]>ids[:-1]),"invalid F0 IDs")
    a,b,c,q=np.unravel_index(ids,(64,)*4)
    m=np.maximum.reduce([a,b,c,q])
    n=(a<m).astype(np.int32)+(b<m)+(c<m)
    pattern=(a<m)+2*(b<m)+4*(c<m)
    cut=np.maximum.reduce([np.where(p<m,p,-1) for p in (a,b,c)])
    inside=(n!=0)|mask[q,m,0,m]
    for p in (a,b,c):
        inside&=(p==m)|mask[q,m,n,p]
    key=(q*64+m)*4+n
    outer=~inside
    return dict(full=key, **{"in":key[inside],"out":key[outer]},
                refine=((key[outer]*65+cut[outer]+1)*8+pattern[outer]))


def _hist(rows,name,keys):
    code=np.array([((g[0]*64+g[1])*4+g[2]) for g in rows],np.int64)
    if name=="refine":
        code=(code*65+np.array([g[5]+1 for g in rows],np.int64))*8+np.array([g[6] for g in rows],np.int64)
    require(np.all(code[1:]>code[:-1]),"noncanonical group order")
    pos=np.searchsorted(code,keys)
    require(np.all(pos<len(code)) and np.array_equal(code[pos],keys),"F0 membership mismatch")
    return np.bincount(pos,minlength=len(rows))


def run(w,mask_sha256,failed_ids,*,low_ids=None):
    """Post-seal mechanism analysis. F0 status is used only after bound calculations."""
    start=perf_counter()
    require(validate(w)==(4,64,32),"wrong matrix dimensions")
    mask=rebuild._mask(w)
    require(sha256(mask.tobytes()).hexdigest()==mask_sha256,"changed mask")
    groups=_layout(mask)
    lib,build=_lib()
    setup=perf_counter()-start
    allrows=[g for name in PARTS for g in groups[name]]
    mat,table,used,solve_s=_prepare(w,allrows,lib)
    reference={128:table}
    answers={}
    offset=0
    for name in PARTS:
        rows=groups[name]
        data=mat[offset:offset+len(rows)]
        offset+=len(rows)
        flags,examples,fallbacks=_real(w,reference,name,rows,data)
        outputs={}
        for i in range(4):
            y=data[:,5+64*i:5+64*(i+1)].copy()
            if len(rows):
                y[np.arange(len(rows)),[g[1] for g in rows]]=0
            view=np.column_stack((data[:,:2],y))
            h=sha256(view.tobytes()).hexdigest()
            if len(rows):
                y[np.arange(len(rows)),[g[1] for g in rows]]=np.iinfo(np.int64).max
            outputs[f"F{i+1}"]=(y.min(axis=1)>>4,h)
        require(np.all(outputs["F4"][0]>=outputs["F3"][0]),"joint domination violation")
        answers[name]=(data[:,:2],flags,examples,fallbacks,outputs)
    # The audit below cannot influence either certificate generation or any bound.
    solving=perf_counter()-start
    failures=_census(failed_ids,mask)
    low=_census(np.array([],dtype=np.uint32) if low_ids is None else low_ids,mask)
    parts={}
    for name in PARTS:
        rows=groups[name]
        populations,r,examples,fallbacks,out=answers[name]
        sizes=populations[:,0]
        bad=_hist(rows,name,failures[name])
        small=_hist(rows,name,low[name])
        require(np.all((bad+small)<=sizes),"census overflow")
        real_ok=r>0
        def summary(ok):
            return dict(groups=int(ok.sum()),inputs=int(sizes[ok].sum()),
                        low=int(small[ok].sum()) if low_ids is not None else None,
                        f0_failure_overlap=int(bad[ok].sum()))
        methods=dict(R=dict(**summary(real_ok),negative=int((r<0).sum()),unresolved=int((r==0).sum()),
                           unresolved_inputs=int(sizes[r==0].sum()),fallbacks=fallbacks,
                           signs_sha256=sha256(r.tobytes()).hexdigest()))
        for method,(scores,h) in out.items():
            ok=scores>0
            stats=summary(ok)
            require(not stats["f0_failure_overlap"],f"F0 failure accepted in {name} {method}")
            stats.update(real_overlap=int(sizes[ok&real_ok].sum()),real_missed=int(sizes[~ok&real_ok].sum()),
                         real_excess=int(sizes[ok&~real_ok].sum()),matrix_sha256=h)
            methods[method]=stats
        a,b=out["F3"][0],out["F4"][0]
        parts[name]=dict(groups=len(rows),inputs=int(sizes.sum()),branches=int(populations[:,1].sum()),
              groups_sha256=real_dp._hash(rows),methods=methods,witnesses=examples,
              full_correct_ceiling=int(sizes[bad==0].sum()),F4_vs_F3=dict(
              gained=int(sizes[(a<=0)&(b>0)].sum()),lost=int(sizes[(a>0)&(b<=0)].sum()),
              tighter=int((b>a).sum()),beyond_grid_error=int((b-a>200).sum())))
    require(parts["in"]["inputs"]+parts["out"]["inputs"]==parts["full"]["inputs"]==64**4
            and parts["refine"]["inputs"]==parts["out"]["inputs"],"incomplete mechanism domain")
    return dict(partitions=parts,mask_sha256=mask_sha256,weight_sha256=real_dp._hash(w),workers=1,
                seconds=perf_counter()-start,solve_s=solve_s,setup_s=setup,through_bounds_s=solving,
                exp_pairs=used,build=build,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
