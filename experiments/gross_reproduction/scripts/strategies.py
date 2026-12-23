from scripts.base import cli,load_model,commit,signature,digest
from pathlib import Path
import json,time,psutil,zipfile,io
import numpy as np
from proofs import sub
from verification.subcheck import validate

def save(path,**arrays):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name,array in arrays.items():
            stream=io.BytesIO()
            np.save(stream,array,allow_pickle=False)
            z.writestr(name+'.npy',stream.getvalue())

def case(name,seed):
    start=time.perf_counter()
    stamp=signature(['proofs/sub.py','proofs/sub.cpp','proofs/cubic.py','scripts/base.py',
                     'scripts/strategies.py','verification/subcheck.py','configs/strategies.json'])
    info,w,k,v=load_model(name,seed)
    src=Path('results/base',f'{name}-{seed}.json')
    base=json.loads(src.read_bytes())
    assert base['model']==info and digest(src.with_suffix('.npz'))==base['cert_sha256']
    root=Path('results/strategies')
    root.mkdir(exist_ok=True)
    out=root/src.name
    cert=out.with_suffix('.npz')
    if out.exists():
        old=json.loads(out.read_bytes())
        assert old['sources']==stamp and old['model']==info and old['base_sha256']==digest(src)
        assert old['cert_sha256']==digest(cert)
        return
    with np.load(src.with_suffix('.npz')) as z:
        mask=np.unpackbits(z['mask'],axis=3,count=v).astype(bool)
        bad=z['bad']
    g,a,meta=sub.run(w)
    assert np.all((a==0)|(a==g))
    t=time.perf_counter()
    data=validate(w,a,mask,bad)
    assert k!=4 or max(data['inclusive_count'])<=base['baseline']['strict_correct']
    check=time.perf_counter()-t
    save(cert,gaps=g,accepted=a)
    record=dict(model=info,sources=stamp,base_sha256=digest(src),cert_sha256=digest(cert),
                performance=meta,check_s=check,bytes=cert.stat().st_size,
                peak_bytes=int(psutil.Process().memory_info().peak_wset),**data)
    commit(out,record)
    print(src.name,max(data['checked_count'])/v**k,data['extra_groups'],len(data['quarantined']),
          meta['wall_s'],check,time.perf_counter()-start,record['peak_bytes'],record['bytes'],flush=True)
if __name__=='__main__':
    p=Path('configs/strategies.json')
    labels=['Brute','Cubic',*sub.names]
    assert len(set(labels))==102
    if not p.exists(): p.write_text(json.dumps(labels,indent=2))
    assert labels==json.loads(p.read_bytes())
    cli(case)
