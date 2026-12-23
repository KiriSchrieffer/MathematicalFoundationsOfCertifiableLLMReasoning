"""Run selected unmodified upstream function bodies offline, without logger or pickle."""
from pathlib import Path
import ast, math, json, hashlib, dataclasses, typing, types, itertools
import numpy as np
import torch
from proofs.cubic import construct,count,paths
from verification.brute import path_logits,direct_logits

class CountTensor: pass
def literal_functions():
    root=Path("upstream/code/gbmi")
    tree=json.loads(Path("upstream/tree.json").read_bytes())
    assert tree['sha']==json.loads(Path('configs/plan.json').read_text())['commit']
    scope=dict(torch=torch, math=math, np=np, CountTensor=CountTensor, cache=__import__('functools').cache,
               dropnan=lambda t:t[~torch.isnan(t)],dataclasses=dataclasses,
               Literal=typing.Literal, ClassVar=typing.ClassVar)
    base='exp_max_of_n/verification/'
    for file,names in [
        ('utils/sequences.py',['count_sequences']),
        (base+'__init__.py',['LargestWrongLogitQuadraticConfig']),
        (base+'cubic.py',['compute_extreme_softmaxed_right_attention_cubic_simple',
                          'compute_largest_wrong_logit_cubic','count_correct_sequences_cubic']),
        (base+'quadratic.py',['compute_extreme_right_attention_quadratic',
                                'compute_extreme_softmaxed_right_attention_quadratic',
                                'compute_largest_wrong_logit_quadratic','count_correct_sequences']),
        (base+'brute_force.py',['run_model_cached'])]:
        raw=(root/file).read_bytes()
        assert hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()==next(
            x['sha'] for x in tree['tree'] if x['path']=='gbmi/'+file)
        body=[n for n in ast.parse(raw).body if getattr(n,'name','') in names and
              not any(isinstance(d,ast.Name) and d.id=='overload' for d in getattr(n,'decorator_list',[]))]
        assert len(names)==len(body)
        exec(compile(ast.Module(body=body,type_ignores=[]),file,'exec',flags=__import__('__future__').annotations.compiler_flag),scope)
    return types.SimpleNamespace(**scope)

def quad(ref,w,gap,eu='mean_query+max_diff',attn='mean_query+diff',scores=None,err=0,search=False,direction=None):
    s,b,d,h,j=map(torch.from_numpy,paths(w))
    if search:
        offset=j.mean(0)
        h,j=h+offset,j-offset
    if scores is not None: s=torch.from_numpy(scores)
    cfg=ref.LargestWrongLogitQuadraticConfig(EUPU_handling=eu,attention_handling=attn,attention_error_handling='exact_EQKE+max_diff_exact')
    scale=math.sqrt(w['E'].shape[1])
    raw=ref.compute_extreme_right_attention_quadratic(s,min_gap=gap)
    raw[0]-=torch.as_tensor(err).reshape(-1,1,1)
    raw[1]+=torch.as_tensor(err).reshape(-1,1,1)
    ext=ref.compute_extreme_softmaxed_right_attention_quadratic(raw,b,min_gap=gap,attn_scale=scale)
    e=w['E']+(w['P'].mean(0) if search else w['P'][-1])
    diff=ref.compute_largest_wrong_logit_quadratic(ext,W_EP=torch.tensor(e),W_U=torch.tensor(w['U']),
          EVOU=h,PVOU=j,min_gap=gap,tricks=cfg,W_EP_direction=None if direction is None else torch.tensor(direction))
    return diff,ref.count_correct_sequences(diff,min_gap=gap)

def witness():
    e=np.zeros((4,3))
    e[:,0]=1
    e[3,1]=1
    w=dict(E=e,P=np.zeros((2,3)),V=np.eye(3),U=np.zeros((3,4)),**{x:np.zeros((3,3)) for x in 'QKO'})
    w['Q'][:2,0]=[-4,8]
    w['K'][1,0]=1
    w['O'][1,2]=1
    w['U'][0,0]=2
    w['U'][2]=[-10,-1,-1,0]
    return w

def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ref=literal_functions()
    w={t:a.astype(float) for t,a in np.load("models/4-64-123.npz").items()}
    tiny={t:(a[:8] if t=='E' else a[:,:8] if t=='U' else a) for t,a in w.items()}
    for model in [tiny,witness()]:
        s,b,d,h,j=map(torch.from_numpy,paths(model))
        scale=math.sqrt(model['E'].shape[1])
        ext=ref.compute_extreme_softmaxed_right_attention_cubic_simple(s,b,scale,pbar=types.SimpleNamespace(update=lambda n:None))
        orig=ref.compute_largest_wrong_logit_cubic(ext,EUPU=d,EVOU=h,PVOU=j)
        mask,detail=construct(model,True)
        np.testing.assert_allclose(orig.numpy().swapaxes(2,3),detail,atol=1e-10)
        assert ref.count_correct_sequences_cubic(orig)==count(mask)
        print('Cubic upstream agrees',len(s),count(mask),np.nanmax(abs(orig.numpy().swapaxes(2,3)-detail)))
    # Exercise authors' cached gather/sum on a fully populated cache.
    s,b,d,h,j=map(torch.from_numpy,paths(tiny))
    cfg=types.SimpleNamespace(n_ctx=4,d_vocab=8)
    model=types.SimpleNamespace(cfg=cfg,blocks=[types.SimpleNamespace(attn=types.SimpleNamespace(attn_scale=math.sqrt(32)))])
    a=b.T[:,:,None]+s
    ex=((a[:,None,:,:]-a.permute(0,2,1)[:,:,:,None])/math.sqrt(32)).exp()
    cache=dict(attn_exp=ex,EVOU=h,PVOU=j,EUPU=d,EPVOU_scaled=ex[...,None]*(j[:,None,None,None,:]+h[None,None,None,:,:]+d[None,None,:,None,:]))
    x=np.array(list(itertools.product(range(8),repeat=4)))
    orig=ref.run_model_cached(model,torch.from_numpy(x),cache=cache).numpy()
    truth=direct_logits(tiny,x)
    # Original shifts each position by its own score, removing positional attention.
    common=((a[:,None,:,:]-a[-1].T[None,:,:,None])/math.sqrt(32)).exp()
    cache.update(attn_exp=common,EPVOU_scaled=common[...,None]*(j[:,None,None,None,:]+h[None,None,None,:,:]+d[None,None,:,None,:]))
    fixed=ref.run_model_cached(model,torch.from_numpy(x),cache=cache).numpy()
    for f in [direct_logits,path_logits]:
        np.testing.assert_allclose(fixed,f(tiny,x),atol=1e-10,rtol=0)
    i=int(np.argmax(np.max(abs(orig-truth),axis=1)))
    record0=dict(seed=123,truncate_vocab=8,count=len(x),argmax_changes=int(sum(orig.argmax(1)!=truth.argmax(1))),
       x=x[i].tolist(),original=orig[i].tolist(),corrected=fixed[i].tolist(),direct=truth[i].tolist(),
       max_error=float(abs(orig-truth).max()),fixed_error=float(abs(fixed-truth).max()))
    print('cached shift',record0)
    Path('results/shift.json').write_text(json.dumps(record0,indent=2))
    wt=witness()
    diff,total=quad(ref,wt,1)
    x=np.array(list(itertools.product(range(4),repeat=2)))
    logits=direct_logits(wt,x)
    good=logits.argmax(1)==x.max(1)
    record=dict(weights={k:a.tolist() for k,a in wt.items()},inputs=x.tolist(),logits=logits.tolist(),
                correct=int(good.sum()),claimed=total,official_wrong_bound=float(diff[0,3,1]),actual=float(logits[12,0]-logits[12,3]))
    print('mean+diff witness',record['correct'],total,record['official_wrong_bound'],record['actual'])
    assert total>good.sum() and record['actual']>0>record['official_wrong_bound']
    Path('results/witness.json').write_text(json.dumps(record,indent=2))

if __name__=='__main__': main()
