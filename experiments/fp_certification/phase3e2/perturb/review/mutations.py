"""Fault injection on a small, fully synthetic Pareto-certificate instance."""
from .oracle import I,U,need,ref,hashes,receipt,HERE
from .. import rows,check,cover
from ...fast import engine
from ...numerics import terminal
from ....phase3c import arithmetic as fp
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import os
import json


def model():
    z=[[0,0],[0,0]]
    return dict(E=[[I,I],[I,I]],P=[[0,0]]*3,Q=z,K=z,V=z,O=z,U=[[0,I+3*U],[I+U,0]])


def activation_cases():
    def entry(i,j,val):
        return [[int(p==i and k==j)*val for k in range(4)] for p in range(4)]
    w=dict(E=[[-I,0,I,0],[I,0,2*I,0],[0,I,0,I]],P=[[0]*4]*3,
          V=entry(2,2,I),O=entry(2,2,I),Q=entry(1,0,2*I),K=entry(0,0,I),U=[[0]*3 for i in range(4)])
    fr=fp.front(w)
    data=SimpleNamespace(t=SimpleNamespace(k=3,v=3,d=4),w=w,front=fr)
    proposals=[[[0],[2],[2]],[[0,1],[2],[2]]]
    for ax in proposals:
        Y=check.activation(data,ax)
        need(Y==terminal._box(w,fr,ax),"mismatched activation")
    need(all(l==r for l,r in check.activation(data,proposals[0])),"singleton identity")
    row=fr[1][2][0]
    low=0
    need(row[:2]==[-I,I] and fp.exp_neg(-I)!=I,"genuine branch")
    old=[fp.rn(s-min(low,s)) for s in row[:2]]
    new=[fp.rn(s-max(low,s)) for s in row[:2]]
    need(old==[0,I] and new==[-I,0],"original sign regression")
    try: fp.exp_neg(old[1])
    except (ValueError,ArithmeticError):pass
    else:raise ArithmeticError("unexpected acceptance of positive exponent input")
    return dict(old=old,new=new,scale=I)


def raw(doc,blocks):
    prefix=json.dumps(doc,separators=(",",":"),sort_keys=True,ensure_ascii=True).encode("ascii")
    return len(prefix).to_bytes(8,"little")+prefix+b"".join(b.tobytes() for b in blocks)


def mutate(lib):
    w=model()
    h=1
    head,stored,labels=cover.generate(lib,w,h)
    data=cover.serialize(head,stored,labels)
    good,ids=check.verify(lib,w,h,data,scalar=True,check_examples=True)
    need(good["hist"]==[1,0,7,0] and ids.tolist()==[0],"known distribution")
    desc,blocks=cover.deserialize(data)
    need(raw(desc,blocks)==data,"independent serialization")
    q,i=next((q,i) for q,group in enumerate(desc["labels"]) for i,z in enumerate(group) if z[0]==2)
    price,wit=desc["labels"][q][i]
    j,mask=wit
    bad=[]
    for name,v in (("invalid_price",[-1,wit]),("too_low",[1,[j,1]]),("too_high",[3,None]),
        ("wrong_rival",[2,[1-j,mask]]),("negative_mask",[2,[j,-1]]),("excess_mask",[2,[j,7]]),
        ("floating_witness",[2,[float(j),mask]]),("wrong_cost",[2,[j,1]]),
        ("missing_witness",[2,None]),("boolean_price",[True,wit])):
        a=deepcopy(desc)
        a["labels"][q][i]=v
        bad.append((name,raw(a,blocks)))
    for name,field,val in (("weight_mismatch","weights","z"),("wrong_radius","h",8),
          ("boolean_radius","h",True),("wrong_schema","version","bad"),("wrong_count","sizes",[]),
          ("missing_query","labels",desc["labels"][:-1])):
        a=dict(desc)
        a[field]=val
        bad.append((name,raw(a,blocks)))
    for name in ("domain","safe_all","band","definite_fail"):
        a=deepcopy(desc)
        a["counts"][name]+=1
        bad.append(("bad_"+name,raw(a,blocks)))
    bad.extend((("truncated",data[:-1]),("surplus",data+b"0"),("invalid_header",bytes(8)+data[8:])))
    for name,payload in bad:
        try: check.verify(lib,w,h,payload,scalar=True)
        except (ArithmeticError,ValueError):continue
        raise ArithmeticError("unexpected acceptance: "+name)
    changed=deepcopy(desc)
    changed["counts"]["band_regions"]+=1
    ok,_=check.verify(lib,w,h,raw(changed,blocks),scalar=True)
    need(ok["hist"]==good["hist"],"telemetry should not change the math")
    return dict(rejected=[k for k,b in bad],baseline=good["hist"],untrusted_telemetry="band_regions")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    paths=[Path(__file__),*(Path(m.__file__) for m in (rows,check,cover,terminal,engine,fp))]
    src=hashes(paths)
    tempfile.tempdir=str(HERE)
    for k in ("TEMP","TMP","TMPDIR"):os.environ[k]=str(HERE)
    with engine.build(cached=True,columns=True,gate=True,parallel=False) as lib:
        summary=mutate(lib)
    need(src==hashes(paths),"changed source")
    report=dict(sources=src,midpoints=activation_cases(),checks=summary)
    receipt("mutations.json",report,args.write)
    print(summary)
