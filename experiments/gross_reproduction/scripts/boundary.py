"""Recover the two discrepant sets without unpickling remote data."""
from scripts.base import *
import re,pickletools,csv
from verification.brute import direct_logits
import mpmath as mp

def margin(w,x):
    mp.mp.dps=70
    e,p,q,k,v,o,u=(mp.matrix(w[t].tolist()) for t in 'EPQKVOU')
    r=mp.matrix([e[int(t),:].tolist()[0] for t in x])+p
    s=(r[3,:]*q)*(r*k).T/mp.sqrt(32)
    z=s.apply(mp.exp)
    logits=(r[3,:]+z*(r*v)*o/sum(z))*u
    return str(logits[max(x)]-max(logits[i] for i in range(64) if i!=max(x)))

def archive(seed):
    buf=Path(f'data/{seed}-fail.db').read_bytes()
    tree=json.loads(Path('upstream/max_of_4.py.json').read_bytes())
    sha=next(x['sha'] for x in tree['tree'] if x['path'].startswith(str(seed)+'_') and x['path'].endswith('/run_batch_loss_accuracy-True'))
    assert hashlib.sha1(b'blob %d\0'%len(buf)+buf).hexdigest()==sha
    batches={}
    for hit in re.finditer(rb'\(\((\d+), 4096\), \{\}\)\x80\x04',buf):
        pos=int(hit[1])
        args=[a for op,a,_ in pickletools.genops(buf[hit.end()-2:hit.end()+180000]) if isinstance(a,(float,bytes))]
        loss,acc,data,elapsed=args
        n=round((1-acc)*4096)
        assert b'LongStorage' in data[:245] and int.from_bytes(data[-32*n-8:len(data)-32*n],'little')==4*n
        batches[pos]=np.frombuffer(data,'<i8',4*n,len(data)-32*n).reshape(n,4)
    assert sorted(batches)==list(range(0,64**4,4096))
    xs=np.vstack(list(batches.values()))
    return set(map(tuple,xs.tolist()))

if __name__=='__main__':
    rows=[]
    for seed in (11130,15662):
        stored=archive(seed)
        ours=set(map(tuple,np.load(f'results/base/4-64-{seed}.npz')['failed'].tolist()))
        _,w,_,_=load_model('4-64',seed)
        assert len(stored)==next(int(r['num_incorrect']) for r in csv.DictReader(open('data/4-64-brute-force.csv')) if int(r['seed'])==seed)
        for x in sorted(stored^ours):
            vals={}
            for dtype in (np.float32,np.float64):
                y=direct_logits(w,np.array([x]),dtype)[0]
                vals[dtype.__name__]=float(y[max(x)]-np.delete(y,max(x)).max())
            rows.append(dict(seed=seed,x=x,in_author_errors=x in stored,in_local_errors=x in ours,
                    author_errors=len(stored),local_errors=len(ours),margin=vals,dps70=margin(w,x)))
    print(rows)
    commit(Path('results/boundary.json'),rows)
