"""Small fabricated score tables and malicious logs. No model or historical paths."""
import os
for env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env]="1"

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
import psutil
from . import policy
from .. import deploy,replay


HERE=Path(__file__).resolve().parent
WEIGHT="0f"*32


def need(ok,detail):
    if not ok:
        raise ArithmeticError(detail)


def fixture(shape,n,seed=1904):
    rng=Random(seed)
    X,Y=shape
    per_query=[]
    table=[]
    positions=[]
    d=sha256()
    queries=[0,1,5,31,60,63]
    todo=n
    for q in range(64):
        size=0
        blocks=[]
        rows=[]
        limit=(n+5)//6 if n!=1 else 1
        for m in range(q,64):
            # Iterate all legal first-maximum cases and count all locations.
            for f in range(4):
                if (q==m)!=(f==3):
                    continue
                locked=0 if f==3 else f
                i,j=[s for s in range(3) if s!=locked]
                nx,ny=m+int(q==m or i>f),m+int(q==m or j>f)
                for u in (range(m+1) if f==3 else [m]):
                    for r in range(0,nx-X+1,X):
                        for c in range(0,ny-Y+1,Y):
                            if todo and q in queries and len(blocks)<limit:
                                key=(size,m,f,u,r,c)
                                positions.append((q,*key))
                                terms=[]
                                if n==1:
                                    terms=[(1,(0,)+(100,)*(X-1),(0,)+(100,)*(Y-1))]
                                else:
                                    for j0 in sorted(rng.sample([t for t in range(64) if t!=m],rng.randint(1,4))):
                                        a=[rng.randint(-12,100) for _ in range(X)]
                                        b=[rng.randint(-12,100) for _ in range(Y)]
                                        a[rng.randrange(X)]=0
                                        b[rng.randrange(Y)]=0
                                        terms.append((j0,tuple(a),tuple(b)))
                                table.append(terms)
                                blocks.append(key)
                                rows.extend([*key,j0,*a,*b] for j0,a,b in terms)
                                todo-=1
                            size+=1
        per_query.append(size)
        count=np.array([size,len(blocks)],np.int64)
        array=np.asarray(rows,np.int64).reshape(-1,7+X+Y)
        d.update(count)
        d.update(array)
    need(not todo,"insufficient locations")
    total=sum(per_query)
    meta=dict(shape=shape,roots=total,dirty=n,scope=total*X*Y,initial=(total-n)*X*Y,
              excluded=64**4-total*X*Y,rows=per_query,directions=sum(map(len,table)),signature=d.hexdigest())
    return meta,table,positions


def original(base,meta,table,locations):
    settings=dict(initial=meta,location_hash=deploy.signature(locations),weight=WEIGHT,graph=policy.LABEL)
    (base/"origin.json").write_bytes(deploy.wire(settings))
    results={}
    logs={}
    for name in deploy.METHODS:
        rec,data,curve=deploy.method(table,meta["shape"],name)
        logs[name]=gzip.compress(data,mtime=0,compresslevel=2)
        (base/(name+".gz")).write_bytes(logs[name])
        results[name]=dict(**rec,trace=sha256(curve).hexdigest(),artifact=sha256(data).hexdigest(),
                           bytes=len(logs[name]),archive_s=0.)
    seal=dict(generation_s=0.,setup_s=0.,settings=settings,results=results)
    (base/"seal.json").write_bytes(deploy.wire(seal))
    return seal,logs


def run():
    counter=Counter()
    example={}
    for shape in deploy.SHAPES:
        for n in (0,1,23,305):
            meta,table,loc=fixture(shape,n)
            header=meta,table,loc
            with TemporaryDirectory(dir=HERE) as tmp:
                folder=Path(tmp)
                seal,logs=original(folder,*header)
                result=policy.verify(folder,*header,weight_sha256=WEIGHT)
                counter["valid_subjects"]+=1
                counter["admitted_methods"]+=len(result["methods"])
                counter["recomputed_actions"]+=sum(x["cuts"] for x in result["methods"].values())
                counter["recomputed_queries"]+=sum(x["rechecks"] for x in result["methods"].values())
                need(result["weight_bound"],"unpinned model")
                if n==0:
                    continue

                def reject(bad, header=header, w=WEIGHT):
                    (folder/"seal.json").write_bytes(deploy.wire(bad))
                    try:
                        policy.verify(folder,*header,weight_sha256=w)
                    except ValueError:
                        counter["rejected_mutations"]+=1
                    else:
                        raise ArithmeticError("forged policy accepted")

                reject(seal,w="ca"*32)
                bad=deepcopy(seal)
                bad["settings"]["graph"]="different"
                reject(bad)
                for field in ("cuts","rechecks","directional_visits","terminal","bytes"):
                    bad=deepcopy(seal)
                    bad["results"]["Boolean"][field]+=1
                    reject(bad)
                coords=deepcopy(loc)
                coords[0]=tuple([loc[0][0],loc[0][1]+1,*loc[0][2:]])
                reject(seal,(meta,table,coords))
                changed=deepcopy(table)
                old=changed[0][0]
                changed[0][0]=old[0],tuple(x-1 for x in old[1]),old[2]
                reject(seal,(meta,changed,loc))
                for name,source in (("Boolean","Symbol"),("Four","Boolean"),
                                    ("Middle","Signal"),("Signal","Middle"),("Symbol","Boolean")):
                    if logs[source]==logs[name]:
                        continue
                    path=folder/(name+".gz")
                    path.write_bytes(logs[source])
                    bad=deepcopy(seal)
                    bad["results"][name]=bad["results"][source]
                    reject(bad)
                    counter["renamed_methods_rejected"]+=1
                    path.write_bytes(logs[name])
                if shape==(3,5) and n==1:
                    relation=replay.masks(shape,table)
                    pretend=replay.charge(shape,relation,gzip.decompress(logs["Symbol"]))
                    true=replay.charge(shape,relation,gzip.decompress(logs["Boolean"]))
                    replay.theorem(shape,"Boolean",pretend,meta["roots"],1)
                    need(true.tolist()!=pretend.tolist(),"no counterexample")
                    example=dict(shape=shape,blocked=[0,0],Boolean=true.tolist(),
                                 Symbol_as_Boolean=pretend.tolist(),old_charge_and_guarantee=True,
                                 independent_policy_check=False)
        counter["roots_"+"x".join(map(str,shape))]=meta["roots"]
    return dict(counts=dict(counter),example=example,sources={str(p.relative_to(HERE.parent)):
                sha256(p.read_bytes()).hexdigest() for p in
                [Path(__file__),HERE/"policy.py",HERE.parent/"deploy.py",HERE.parent/"strategy.py",
                 HERE.parent/"replay.py",HERE.parent/"tiles.cpp"]})


if __name__=="__main__":
    psutil.Process().cpu_affinity([17])
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    answer=json.loads(json.dumps(run()))
    path=HERE/"policy_results.json"
    if args.write:
        with path.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(answer,stream,indent=2)
            stream.write("\n")
    need(answer==json.loads(path.read_bytes()),"changed receipt")
    print(answer)
