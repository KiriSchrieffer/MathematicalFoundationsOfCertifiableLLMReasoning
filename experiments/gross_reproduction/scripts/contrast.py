import re,pickletools
from scripts.base import *
from proofs import sub
from verification.reference import literal_functions,quad
import torch
def archived():
    a=Path('data/main123-find_min_gaps.db').read_bytes()
    gg={}
    for hit in re.finditer(b'gbmi.exp_max',a):
        i=hit.start()-13
        r=[r for o,r,p in pickletools.genops(a[i:i+150000]) if isinstance(r,(str,bytes))]
        raw=next(b for b in r if isinstance(b,bytes))
        assert b'LongStorage' in raw[:250]
        g=np.frombuffer(raw[-131072:],'<i8').reshape(64,64,4)
        gg[sub.names.index(sub.label(r[7] if r[7]!='torch._utils' else r[3],r[3],r[5]))]=g
    return np.stack([gg[i] for i in range(100)])
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ref=literal_functions()
    w=load_model('4-64',123)[1]
    gaps=sub.run(w,center_search=False)[0]
    centered=sub.run(w,center_search=True)[0]
    orig=archived()
    blob=Path('data/main123-shared_proof_search.db').read_bytes()
    start=blob.index(b'W_EP')-17
    buffers=[arg for _,arg,_ in pickletools.genops(blob[start:]) if isinstance(arg,bytes)]
    _,_,_,h,j=sub.paths(w)
    diff=lambda a,b:float(abs(np.frombuffer(a[-4*b.size:],'<f4').reshape(b.shape)-b).max())
    errors=[diff(buffers[2],h),diff(buffers[3],j),diff(buffers[2],h+j.mean(0)),diff(buffers[3],j-j.mean(0))]
    assert max(errors[2:])<2e-5
    print('raw EVOU PVOU and centered EVOU PVOU errors',errors)
    print('gap cells, raw differences, centered differences',orig.size,(orig!=gaps).sum(),(orig!=centered).sum())
    for i in [0,1]:
        o=orig[i]
        print(np.unique(o,return_counts=True))
        ix=np.argwhere(gaps[i]!=o)
        print([(a,b,c,o[a,b,c],gaps[i,a,b,c]) for a,b,c in ix[:8]])
        gap=torch.tensor(o)
        for search in [True,False]:
            diff,n=quad(ref,w,gap,eu=sub.EU[0],attn=sub.ATTN[i],search=search)
            print('orig gap, search EU?',search,n,n/64**4)
