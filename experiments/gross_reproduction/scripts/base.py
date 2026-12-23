"""Run from the experiment root. A JSON record is the commit point for each case."""
import os
for lib in ('OPENBLAS','OMP','MKL'): os.environ[lib+'_NUM_THREADS']='1'
import json,time,hashlib,sys,argparse
from pathlib import Path
import numpy as np
import psutil
from proofs.cubic import paths,construct,count
from verification import brute, check

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def signature(files):
    return {p:digest(p) for p in ['configs/plan.json','PROTOCOL.md',*files]}
def load_model(name,seed):
    info=json.loads(Path('models',name+'.json').read_bytes())['models'][str(seed)]
    k,v=map(int,name.split('-')[-2:])
    assert info['seed']==seed and info['file']==f'models/{name}-{seed}.npz'
    assert digest(info['file'])==info['sha256']
    w={t:x.astype(float) for t,x in np.load(info['file'],allow_pickle=False).items()}
    sizes=dict(E=(v,32),P=(k,32),U=(32,v),**dict.fromkeys('QKVO',(32,32)))
    assert {t:x.shape for t,x in w.items()}==sizes and all(np.isfinite(x).all() for x in w.values())
    return info,w,k,v
def commit(out,record):
    tmp=out.with_suffix('.partial')
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False))
    tmp.replace(out)

def base(name,seed,folder='base'):
    plan=json.loads(Path('configs/plan.json').read_bytes())
    stamp=signature(['scripts/base.py','proofs/cubic.py','verification/brute.cpp','verification/brute.py','verification/check.py'])
    info,w,k,v=load_model(name,seed)
    root=Path('results',folder)
    root.mkdir(exist_ok=True)
    out=root/f'{name}-{seed}.json'
    cert=out.with_suffix('.npz')
    if out.exists():
        old=json.loads(out.read_bytes())
        assert old['sources']==stamp and old['model']==info and digest(cert)==old['cert_sha256']
        return
    t=time.perf_counter()
    if k==4:
        stats,bad=brute.run(w,plan['brute_workers'])
        ids=np.array(stats.pop('bad_ids'),np.int32)
        wrong=np.stack(np.unravel_index(ids,(v,)*k),1)
        assert stats['audit']['max_logit_error']<1e-9
        kind="exhaustive"
    else:
        stats,wrong=check.sample(w,plan['rng_salt']+seed+v*100000+k*10000,plan['sample_n'])
        bad=np.array([])
        kind="iid"
    a=time.perf_counter()
    mask=construct(w)
    result=count(mask)
    b=time.perf_counter()
    chk=check.check_groups(w,mask,wrong,plan['guard'])
    assert chk['accepted']==result
    if k==4: assert result<=stats['strict_correct']
    c=time.perf_counter()
    np.savez_compressed(cert,mask=np.packbits(mask,axis=-1),bad=bad,failed=wrong.astype(np.uint8))
    s,pos,d,h,j=paths(w)
    spectrum=np.linalg.svd(s+pos.mean(1,keepdims=True),compute_uv=False)
    diag=dict(sv=spectrum[:4].tolist(),ratio=float(spectrum[0]/spectrum[1]),direct_range=float(np.ptp(d,axis=1).max()),
              pv_range=float(np.ptp(j,axis=1).max()),copy=int((h.argmax(1)==np.arange(v)).sum()))
    record=dict(model=info,sources=stamp,kind=kind,baseline=stats,cubic=result/v**k,check=chk,mechanism=diag,
                baseline_s=a-t,cubic_s=b-a,check_s=c-b,cert_sha256=digest(cert),bytes=cert.stat().st_size,
                peak_bytes=int(psutil.Process().memory_info().peak_wset))
    commit(out,record)
    print(out.name,stats['accuracy'],record['cubic'],[round(x,4) for x in (a-t,b-a,c-b)],record['peak_bytes'],flush=True)

def cli(fn):
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',nargs='*',default=['4-64','5-64','10-64','10-128','20-64'])
    parser.add_argument('--limit',type=int,default=151)
    args=parser.parse_args()
    seeds=list(map(int,Path('upstream/code/notebooks_jason/max_of_4_seeds.txt').read_text().split()))
    for name in args.cases:
        order=[123,124,125] if name.startswith('train') else [123]+[s for s in seeds if s!=123]
        for s in order[:args.limit]: fn(name,s)
if __name__=='__main__': cli(base)
