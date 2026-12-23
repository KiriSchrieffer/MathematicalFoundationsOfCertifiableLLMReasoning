"""Trace audit for the original exploratory models. Reconstruct the policies from raw weights."""
from pathlib import Path
import psutil
from . import study as s,supplement as extra
from ..trial.config import read,put,require,digest
from ..scripts.pilot import source

OUT=s.d.HERE/"policy_history"


def main():
    psutil.Process().cpu_affinity([16])
    receipts=[]
    digest0=digest(s.d.HERE/"referee/policy.py")
    with s.d.build() as (lib,kernel,config):
        for panel,seed,checksum in read(s.OUT/"closed.json"):
            path=s.OUT/panel/str(seed)
            require(digest(path/"complete.json")==checksum,"changed historical output")
            built=OUT/panel/(str(seed)+".json")
            tag=extra.verify_policy(lib,kernel,source(panel,seed),path,built)
            data=read(built)
            require(data["algorithm"]==digest0 and
                    all(r["weight_bound"] and r["seal"]==digest(path/n/"seal.json")
                        for n,r in data["reports"].items()),"model binding")
            receipts.append((panel,seed,tag))
            print(panel,seed,len(receipts),flush=True)
    require(len(receipts)==183 and digest0==digest(s.d.HERE/"referee/policy.py"),"changed run")
    if not (OUT/"receipt.json").exists():put(OUT/"receipt.json",receipts)
    else:require(s.wire(receipts)==(OUT/"receipt.json").read_bytes(),"different replay")


if __name__=="__main__":main()
