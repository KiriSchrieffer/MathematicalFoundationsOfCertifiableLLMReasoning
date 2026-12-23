"""Release gate. Does not regenerate candidates. Rebuild coverage from artifacts."""
from scripts.base import *
from scripts.summary import batch, read
from scripts.extract import reseed
from verification import stable,subcheck
import csv,collections

if not __debug__: raise RuntimeError("Use an interpreter with assertions enabled")

def recover_bad(x,v):
    b=np.zeros((v,v,4),int)
    if len(x):
        q=x[:,-1]
        m=x.max(1)
        low=x[:,:-1]<m[:,None]
        t=np.where(low,x[:,:-1],-1).max(1)
        np.maximum.at(b,(q,m,low.sum(1)),np.where(t<0,v,m-t))
    return b

def audit_case(name,seed):
    file=f'{name}-{seed}'
    rec,w,k,v=load_model(name,seed)
    assert rec['model_seed']==reseed(seed,'model')
    if 'log' in rec:
        assert digest(rec['log'])==rec['log_sha256']
        ds=reseed(seed,'dataset_seed')
        assert rec['dataset_seed']==ds and rec['train_seed']==reseed(ds,'train')
        with open(rec['log']) as stream:
            rows=list(csv.DictReader(stream))
            assert len(rows)==3000
            assert all(int(row['step'])==i and np.isfinite(float(row['pre_update_loss'])) and
                       0<=int(row['pre_update_correct'])<=128 and int(row['total'])==128
                       for i,row in enumerate(rows,1))
    data=[]
    for folder in ['base','strategies']:
        path=Path('results',folder,file+'.json')
        r=json.loads(path.read_bytes())
        assert r['model']==rec and all(digest(p)==sha for p,sha in r['sources'].items())
        assert digest(path.with_suffix('.npz'))==r['cert_sha256'] and path.with_suffix('.npz').stat().st_size==r['bytes']
        data.append(r)
    b,s=data
    assert s['base_sha256']==digest(Path('results/base',file+'.json'))
    with np.load(Path('results/base',file+'.npz')) as z:
        mask=np.unpackbits(z['mask'],axis=3,count=v).astype(bool)
        bad=z['bad']
        failed=z['failed'].astype(int)
    with np.load(Path('results/strategies',file+'.npz')) as z:
        a=z['accepted']
        gaps=z['gaps']
    assert gaps.shape==a.shape and gaps.dtype==np.uint8 and (gaps>=1).all() and (gaps<v).all()
    assert np.all((a==0)|(a==gaps))
    acc=b['baseline']
    assert acc['accuracy']==acc['correct']/acc['total'] and (failed<v).all()
    if k==4:
        assert acc['total']==v**k and len(failed)==v**k-acc['strict_correct']
        assert acc['incorrect']+acc['correct']==v**k
        assert acc['audit']['fp64_disagreements']==0
        assert np.array_equal(bad,recover_bad(failed,v))
        assert (np.diff(np.ravel_multi_index(failed.T,(v,)*4))>0).all()
        assert acc['audit']['max_logit_error']<1e-9
        assert b['check']['accepted']<=acc['strict_correct']
    else:
        assert acc['total']==32768 and len(failed)==acc['total']-acc['correct']
        assert acc['max_logit_error']<1e-9 and acc['seed']==20261212+seed+v*100000+k*10000
    t=time.perf_counter()
    n=stable.check(w,mask)
    elapsed=time.perf_counter()-t
    assert n==b['check']['accepted'] and n/v**k==b['cubic']
    if len(failed):
        m=failed.max(1); q=failed[:,-1]
        low=failed[:,:-1]<m[:,None]
        nlow=low.sum(1)
        inside=(~low|mask[q[:,None],m[:,None],nlow[:,None],failed[:,:-1]]).all(1)
        assert not np.where(nlow,inside,mask[q,m,0,m]).any()
    checked=subcheck.validate(w,a,mask,bad)
    assert all(checked[t]==s[t] for t in checked)
    assert not checked['quarantined']
    assert all(0<=x<=y<=v**k for x,y in zip(s['checked_count'],s['inclusive_count']))
    assert all(0<=y<=x+1e-9 for x,y in s['performance']['qk_err']+s['performance']['eu_err'])
    return dict(case=file,base=digest(Path('results/base',file+'.json')),sub=digest(path),certified=n,
                extra=s['extra_groups'],groups=b['check']['groups'],union=s['union_groups'],
                time_s=elapsed,failed=len(failed),exhaustive=k==4,correct=acc['correct'],total=acc['total'])

def main():
    out=Path('results/review')
    out.mkdir(exist_ok=True)
    stamp=signature(['verification/stable.py','verification/replay.py','verification/subcheck.py','scripts/base.py','scripts/summary.py'])
    summary={}
    wanted=sys.argv[1:] or ['official','R3','controls']
    for kind in wanted:
        rows=[]
        configs=json.loads(Path('configs/plan.json').read_bytes())['configs'] if kind=='official' else [(4,64)]
        for k,v in configs:
            for name,seed in batch(k,v,kind):
                file=f'{name}-{seed}'
                rec=audit_case(name,seed)
                rows.append(rec)
                if len(rows)%50==0: print('audited',kind,len(rows),file,flush=True)
        assert len(rows)==len(set(r['case'] for r in rows))
        agg=dict(models=len(rows),strategies=len(rows)*101,exhaustive=sum(r['exhaustive'] for r in rows),
            **{key:sum(r[key] for r in rows) for key in ['groups','union','extra','time_s','failed','total','correct']})
        print(kind,agg,flush=True)
        dst=out/(kind+'.json')
        if dst.exists():
            previous=json.loads(dst.read_bytes())
            assert previous['sources']==stamp
            for old,new in zip(previous['records'],rows,strict=True):
                assert all(old[k]==val for k,val in new.items() if k!='time_s')
        else:
            commit(dst,dict(sources=stamp,totals=agg,records=rows))
if __name__=='__main__': main()
