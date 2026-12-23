"""Regression against upstream numerical routines on small in-domain inputs."""
from scripts.base import load_model
from proofs import sub
from verification.reference import literal_functions,quad,witness
import numpy as np
import torch

def compare(w):
    ref=literal_functions()
    gaps,accepted,meta=sub.run(w)
    y=w['E']+w['P'].mean(0)
    for i,(scores,eps,actual) in enumerate(sub.decompose(w)):
        e=i//2
        ea=sub.EU[e]
        a=sub.ATTN[i%2]
        idx=10*i+2*e+i%2
        kw=dict(eu=ea,attn=a,scores=scores,err=eps,direction=sub.direction(y,w['U']) if e==3 else None)
        gap=torch.ones_like(torch.as_tensor(gaps[idx]),dtype=torch.long)
        for g in reversed(range(1,len(y))):
            diff,_=quad(ref,w,g,search=True,**kw)
            gap[diff<0]=g
        np.testing.assert_array_equal(gap.numpy(),gaps[idx])
        diff,total=quad(ref,w,gap,**kw)
        np.testing.assert_array_equal((gap*(diff<0)).numpy(),accepted[idx])
        print(sub.names[idx],total,'match')
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    w=load_model('4-64',123)[1]
    # Keep the largest eight tokens so both signs occur.
    for key in ['E','U']:
        w[key]=w[key][-8:] if key=='E' else w[key][:,-8:]
    compare(w)
    wt=witness()
    ref=literal_functions()
    _,a,_=sub.run(wt)
    diff,total=quad(ref,wt,1)
    print('witness',total,a[4].sum())
    assert total==7 and a[4,0,3,1]==1
