"""Second enumeration, independent of C++ summation order. Max-of-4 seed 123 only."""
from scripts.base import *
if __name__=='__main__':
    info,w,k,v=load_model('4-64',123)
    z=np.load('results/base/4-64-123.npz')
    b=json.loads(Path('results/base/4-64-123.json').read_bytes())['baseline']
    t=time.perf_counter()
    e,p,q,key,val,o,u=(w[a] for a in 'EPQKVOU')
    r=e[:,None,:]+p
    skip=r[:,-1]@u
    values=r@val@o@u
    scores=np.einsum('qd,tid->qti',r[:,-1]@q,r@key)/np.sqrt(32.)
    failed=[]; correct=0; minabs=np.inf
    for start in range(0,v**k,32768):
        x=np.stack(np.unravel_index(np.arange(start,start+32768),(v,)*k),1)
        m=x.max(1); last=x[:,-1]
        s=scores[last[:,None],x,np.arange(k)]
        a=np.exp(s-s.max(1,keepdims=True))
        a/=a.sum(1,keepdims=True)
        logits=skip[last]+np.einsum('ni,nij->nj',a,values[x,np.arange(k)])
        correct+=int((logits.argmax(1)==m).sum())
        row=np.arange(len(x))
        target=logits[row,m]
        logits[row,m]=-np.inf
        margin=target-logits.max(1)
        minabs=min(minabs,abs(margin).min())
        failed.append(x[margin<=0])
    assert correct==b['correct'] and np.array_equal(np.vstack(failed),z['failed'])
    print('All failed IDs agree',correct,minabs)
    out=Path('results/second-enumeration.json')
    if not out.exists(): commit(out,dict(model=info,correct=correct,min_abs_margin=float(minabs),
        total=v**k,wall_s=time.perf_counter()-t,failed_ids_sha256=hashlib.sha256(np.vstack(failed).astype('u1')).hexdigest()))
