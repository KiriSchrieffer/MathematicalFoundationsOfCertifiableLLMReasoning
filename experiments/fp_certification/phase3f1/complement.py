"""Verify F0 completeness by recomputing the complement of a certified set.

Generation uses raw weights and proposed rank orders only. The comparison
opens F0 files after all models have returned their complete nonpositive IDs.
"""
import os
for z in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[z]="1"
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import argparse,ctypes as ct,gzip,io,json,tempfile
import psutil
from .base import E,OUT,source,sha,need,compile_cpp,receipt
from .machine import Front,machine,np,weights
from .residuals import gridline
from .point_truth import decode,evaluate


@contextmanager
def generator():
    with tempfile.TemporaryDirectory() as d:
        name=compile_cpp(d,"rest",flags=(["-shared"] if os.name=="nt" else ["-shared","-fPIC"]))
        mod=ct.CDLL(name)
        i=ct.c_int
        mod.rest.argtypes=[i,i,np.ctypeslib.ndpointer(dtype=np.int16,flags="C_CONTIGUOUS"),
                           i,np.ctypeslib.ndpointer(dtype=np.uint32,flags="C_CONTIGUOUS")]
        mod.rest.restype=i
        try:yield mod
        finally:
            if os.name=="nt":
                import _ctypes
                _ctypes.FreeLibrary(mod._handle)


def compute(seed,lib,gen):
    k=4 if seed<=61096 else 5
    shape=f"{k}-64"
    W=weights(shape,seed)
    model=E/f"results/confirm_v1/training/{shape}/{seed}/model.npz"
    path=E/f"results/confirm_v1/proof/{shape}/{seed}/orders"
    order=sha256()
    stream=sha256()
    ids=[]
    close=[]
    ties=[]
    examined=0
    out=np.empty(64**(k-1),dtype=np.uint32)
    shifts=np.arange(6*(k-1),-1,-6,dtype=np.uint32)
    for q in range(64):
        raw=gzip.decompress(source(path/f"q{q}.gz"))
        order.update(raw)
        pack=np.frombuffer(raw,"<i2").reshape((64,k,64,7))
        count=gen.rest(k,q,pack,len(out),out)
        need(0<=count<=len(out),("residual enumerator",seed,q,count))
        if not count:continue
        examined+=count
        out[:count].sort()
        need((out[1:count]>out[:count-1]).all(),"duplicate ID")
        stream.update(out[:count].tobytes())
        f=Front(lib,W,q)
        for j in range(0,count,32768):
            block=out[j:min(j+32768,count)]
            seq=((block[:,None]>>shifts)&63).astype(np.uint8)
            target=np.max(seq,axis=1)
            values=f.run(seq)
            at=np.arange(len(seq))
            true=values[at,target].copy()
            values[at,target]=-np.inf
            opponent=np.max(values,axis=1)
            values[at,target]=true
            ids.append(block[true<=opponent])
            ties.extend(block[true==opponent].tolist())
            for i in np.flatnonzero(abs(true.astype(np.float64)-opponent)<=2.0**(-20)).tolist():
                close.append((seq[i].tolist(),gridline(values[i])))
    failures=np.sort(np.concatenate(ids)) if ids else np.empty(0,dtype=np.uint32)
    need((failures[1:]>failures[:-1]).all(),"global disjointness")
    if close:
        tensors={t:[[decode(x) for x in row] for row in z.view("<u4").tolist()] for t,z in W.items()}
        outputs=evaluate(tensors,[x for x,_ in close])
        need(outputs==[y for _,y in close],"independent near tie")
    return dict(seed=seed,shape=shape,domain=64**k,evaluated=examined,certified=64**k-examined,
                nonpositive=len(failures),ties=sorted(ties),near=len(close),
                eligible_sha=stream.hexdigest(),model_sha=sha(source(model)),order=order.hexdigest(),
                negative_sha=sha(failures.tobytes())),failures


def job(task):
    seeds,no=task
    cpus=psutil.Process().cpu_affinity()
    psutil.Process().cpu_affinity([cpus[(no*2)%len(cpus)]])
    rows=[]
    with generator() as gen,machine() as lib:
        for i,seed in enumerate(seeds,1):
            rows.append(compute(seed,lib,gen))
            if i%6==0:print(seed,"evaluated",flush=True)
    return rows


def run(save,workers,sample):
    plan=list(range(61001,61097))+list(range(62001,62033))
    if sample:
        need(not save and set(sample)<=set(plan),"partial run")
        plan=sample
    if workers==1:allrows=job((plan,0))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results=pool.map(job,[(plan[i::workers],i) for i in range(workers)])
            allrows=[x for packet in results for x in packet]
    need(sorted(x["seed"] for x,_ in allrows)==sorted(plan),"model list")
    # Independently reconstructed values and signed proof report, loaded after generation.
    valid={u["seed"]:u for u in json.loads((OUT/"panel.json").read_bytes())["models"]}
    covered={u["seed"]:u for u in json.loads((OUT/"bridge.json").read_bytes())["models"]}
    counts=Counter()
    archive=[]
    for r,ids in sorted(allrows,key=lambda x:x[0]["seed"]):
        seed=r["seed"]
        group=E/f"results/confirm_v1/proof/{r['shape']}/{seed}"
        meta=json.loads(source(group/"orders/seal.json"))
        need(r["order"]==valid[seed]["order_sha"]==meta["content"] and
             r["model_sha"]==meta["header"]["source"] and r["certified"]==covered[seed]["lower"][-1],"coverage")
        f0="fail.npy" if seed<=61096 else "failed.npy.gz"
        raw=source(group/f0)
        if f0.endswith(".gz"):raw=gzip.decompress(raw)
        before=np.load(io.BytesIO(raw),allow_pickle=False)
        need(before.dtype==np.uint32 and np.array_equal(before,ids),("missed original labels",seed))
        tie=[]
        for record in json.loads(source(group/"audit.json"))["truth"]["ties"]:
            if record["highest"]:
                x=0
                for token in record["tokens"]:x=x*64+token
                tie.append(x)
        need(sorted(tie)==r["ties"],"tie identities")
        for field in ["domain","certified","evaluated","nonpositive","near"]:counts[field]+=r[field]
        counts["ties"]+=len(tie)
        counts["models"]+=1
        archive.append(r)
    if not sample:
        need(counts["domain"]==counts["certified"]+counts["evaluated"]==35970351104 and
             counts["nonpositive"]==31371789 and counts["ties"]==6,"ledger")
        receipt("complement.json",dict(summary=dict(counts),models=archive),save)
    print(counts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4,choices=range(1,9))
    p.add_argument("--sample",nargs="+",type=int)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    run(args.save,args.workers,args.sample)
