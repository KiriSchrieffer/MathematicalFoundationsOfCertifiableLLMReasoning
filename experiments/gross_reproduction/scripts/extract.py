"""Static disassembly ONLY. Never load pickle objects, checkpoints, or shelf code."""
from pathlib import Path
import hashlib, pickletools, re, json, struct
import numpy as np

seeds=[int(x) for x in Path('upstream/code/notebooks_jason/max_of_4_seeds.txt').read_text().split()]
def reseed(x,label):
    return int.from_bytes(b'\0'+hashlib.md5(json.dumps([x,label],separators=(',',':')).encode()).digest()[:3],'little')
assert reseed(123,'model')==613947648
lookup={reseed(s,'model'):s for s in seeds}
assert len(lookup)==151

def extract(k,v):
    name=f'{k}-{v}'
    db=Path('data',name+'.db').read_bytes()
    index=json.loads(Path(f'upstream/max_of_{k}'+('_d_vocab_128' if v==128 else '')+'.py.json').read_bytes())
    assert hashlib.sha1(b'blob %d\0'%len(db)+db).hexdigest()==next(i['sha'] for i in index['tree'] if i['path']=='train_or_load_model')
    fields=dict(n_layers=1,n_heads=1,d_head=32,d_model=32,n_ctx=k,d_vocab=v,d_vocab_out=v,
                act_fn=None,d_mlp=None,attn_only=True,normalization_type=None,use_attn_scale=True,
                positional_embedding_type='standard',attention_dir='causal')
    shapes={'W_E':(v,32),'W_pos':(k,32),'W_U':(32,v),**{'W_'+x:(32,32) for x in 'QKVO'},
            **{'b_'+x:(v if x=='U' else 32,) for x in 'QKVOU'}}
    records={}
    for hit in re.finditer(b'gbmi[.]model\x94\x8c\x07RunData',db):
        offset=hit.start()-13
        block=db[offset:offset+600000]
        ops=[(o.name,True if o.name=='NEWTRUE' else a) for o,a,p in pickletools.genops(block) if o.name!='MEMOIZE' and p>400000]
        cfg={a:ops[i+1][1] for i,(o,a) in enumerate(ops) if isinstance(a,str) and (a in fields or a=='seed')}
        seed=lookup[cfg.pop('seed')]
        assert cfg==fields and seed not in records,(cfg,seed)
        w={}
        for i,(op,key) in enumerate(ops):
            if key not in shapes: continue
            buf=next(b for o,b in ops[i+1:i+20] if o=='BINBYTES')
            n=int(np.prod(shapes[key]))
            assert b'FloatStorage' in buf[:245] and b'cpu' in buf[:245]
            assert struct.unpack_from('<q',buf,-4*n-8)[0]==n
            arr=np.frombuffer(buf,'<f4',n,len(buf)-4*n).reshape(shapes[key])
            assert np.isfinite(arr).all()
            if key.startswith('b_'): assert not arr.any()
            else: w['P' if key=='W_pos' else key[-1]]=arr
        assert {a for _,a in ops if a in shapes}==set(shapes) and set(w)==set('EPQKVOU')
        file=Path('models',f'{name}-{seed}.npz')
        if not file.exists(): np.savez(file,**w)
        with np.load(file,allow_pickle=False) as archive:
            assert all(np.array_equal(archive[t],w[t]) for t in w)
        records[seed]=dict(seed=seed,model_seed=reseed(seed,'model'),offset=offset,file=file.as_posix(),
                           sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    assert set(records)==set(seeds),len(records)
    return dict(commit=index['sha'],config=fields,source_sha256=hashlib.sha256(db).hexdigest(),models=records)

if __name__=='__main__':
    for k,v in [(4,64),(5,64),(10,64),(10,128),(20,64)]:
        info=extract(k,v)
        Path(f'models/{k}-{v}.json').write_text(json.dumps(info,indent=2))
        print(k,v,len(info['models']),info['models'][123],flush=True)
