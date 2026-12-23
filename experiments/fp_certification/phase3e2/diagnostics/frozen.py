"""Read-only witness access, anchored to archived Phase 3E digests."""
import csv
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import product
import json
from pathlib import Path
import numpy as np
from ...phase3c.checker import load_official, require
from ...phase3d2.fresh import external
from ...phase3d2.experiment import wire

HERE=Path(__file__).resolve().parent
FP=HERE.parents[1]
RELEASE=FP/"phase3e"
ANCHOR="6f5208411367ea015c08638277be592757b7a8aeb7299fd99eee80ace627b1ac"
MISSED="2b192b339eef4e5cc168652bbe2f51247b6a780bc421b500402a0ee4d94d2c07"
FREEZE="07d2cd99273cd0c434e8d6454e32f9b867f437f2408e69cfe6442a5ce7cc9ccb"


def sha(data):
    return sha256(data).hexdigest()


def archive_index():
    data=(RELEASE/"release.json").read_bytes()
    require(sha(data)==ANCHOR,"release manifest drift")
    register=json.loads(data)
    require(register["snapshot"]==FREEZE and register["sha256"]["report/missed_inputs.csv"]==MISSED,
            "wrong snapshot or input table")
    lock=(FP/"phase3d2"/"freeze.json").read_bytes()
    require(sha(lock)==FREEZE,"changed protocol")
    for k,v in json.loads(lock)["sources"].items():
        require(sha((FP/"phase3d2"/k).read_bytes())==v,f"changed source {k}")
    return register["sha256"]


def load(path,index):
    raw=(RELEASE/path).read_bytes()
    require(sha(raw)==index[path],f"changed Phase 3E artifact {path}")
    return raw


def cases():
    index=archive_index()
    path="report/missed_inputs.csv"
    fields=("seed","input_id","t0","t1","t2","t3","target","rival","low","terminal_record",
            "depth","size","contains_failure","F4_ticks44","gate_ticks44")
    rows=[{k:(int(value) if k in fields else value) for k,value in r.items()}
          for r in csv.DictReader(StringIO(load(path,index).decode("utf-8-sig")))]
    require(len(rows)==len({(r["cohort"],r["seed"],r["input_id"]) for r in rows})==517,
            "incorrect retained population")
    return rows


def identifier(x):
    a,b,c,q=x
    return ((a*64+b)*64+c)*64+q


def decode(n):
    return tuple((n>>shift)&63 for shift in (18,12,6,0))


def sample(name,r):
    return name, r["seed"], r["input_id"]


def path_index(records):
    """Reconstruct deterministic breadth-first sibling ownership, no F0."""
    parent={}
    line=[]
    j=0
    for depth in range(5):
        next_line=[]
        base=j
        while j<len(records) and records[j][1]==depth:
            row=records[j]
            root,d,axes,b,h,n,lower,gate=row
            require(0<=b<=h<=1 and n>0 and lower<=gate and b==int(lower>=16),"record")
            if depth:
                parent[j]=line[(j-base)//2]
                p=records[parent[j]]
                require(p[0]==root and n<p[5],"parent")
                if (j-base)%2:
                    s=records[j-1]
                    require(s[5]+n==p[5],"child counts")
                    cuts=0
                    for a,c,z in zip(axes,s[2],p[2],strict=True):
                        if a!=c or a!=z:
                            require(sorted(a+c)==z and len(set(z))==len(z),"overlap")
                            cuts+=1
                    require(cuts==1,"not a binary cut")
            if not b and n>1 and depth<4:
                next_line.append(j)
            j+=1
        require(not depth or j-base==2*len(line),"missing child")
        line=next_line
    require(j==len(records),"ordering")
    return parent


class Frozen:
    def __init__(self,cohort,seed):
        index=archive_index()
        folder=f"results/{cohort}/{seed}/"
        get=lambda name:load(folder+name,index)
        if cohort=="official":
            w=load_official(seed)
        else:
            require(cohort=="prospective","cohort")
            get("model.npz")
            w=external(RELEASE/folder/"model.npz")
        self.w=w
        self.cohort,self.seed=cohort,seed
        self.weight=sha(wire(w))
        rev=json.loads(get("seal.json"))
        require(rev["version"]==FREEZE and rev["production"]["weights"]==self.weight,"model")
        truth=json.loads(get("truth.json"))
        self.fail=set(np.load(BytesIO(get("fail.npy")),allow_pickle=False).tolist())
        self.low=set(np.load(BytesIO(get("low.npy")),allow_pickle=False).tolist())
        require(len(self.fail)==truth["failed"] and len(self.low)==truth["low"] and
                not self.fail.intersection(self.low),"F0 masks")
        self.sets={}
        self.wire={}
        for policy in ("root","signal","middle"):
            data=gzip.decompress(get(policy+".json.gz"))
            expected=(rev["production"]["root"] if policy=="root" else rev["production"]["policies"][policy])
            require(expected["sha256"]==sha(data),"decompressed hash")
            doc=json.loads(data)
            require(doc["seed"]==seed and doc["cohort" if policy=="root" else "policy"]==
                    (cohort if policy=="root" else policy),"ledger")
            require(doc["normalized" if policy=="root" else "model_sha256"]==self.weight,"weight binding")
            self.wire[policy]=expected["sha256"]
            self.sets[policy]=doc
        self.roots=self.sets["root"]["roots"]
        self.signal=self.sets["signal"]["records"]
        self.proofs=dict(self.sets["signal"]["proofs"])
        self.parents=path_index(self.signal)
        self.stop=set(self.parents.values())

    def path(self,j):
        indices=[j]
        while j in self.parents:
            j=self.parents[j]
            indices.append(j)
        return indices[::-1]

    def membership(self,policy):
        # Only the complete residual lattice is expanded, never accepted ancestors.
        seen={}
        for i,(root,d,axes,b,h,_,*_) in enumerate(self.sets[policy]["records"]):
            if d==0:
                for x in product(*axes):
                    number=identifier(x)
                    require(number not in seen,"overlap at depth zero")
                    seen[number]=None if h else i
            else:
                for x in product(*axes):
                    number=identifier(x)
                    if seen[number] is not None:
                        seen[number]=None if h else i
        require(self.fail<=seen.keys() and all(seen[x] is not None for x in self.fail),
                "archived overlap with F0 failure")
        return {i:t for i,t in seen.items() if t is not None and i not in self.fail}
