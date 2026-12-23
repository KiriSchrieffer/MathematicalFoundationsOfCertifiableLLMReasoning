"""Local v1 snapshot. Refuse to overwrite, re-hash in place, never launch any trial."""
import argparse
from datetime import datetime,timezone
from hashlib import md5,sha256
from importlib import metadata
import json
import platform
import subprocess
from pathlib import Path
from ..phase3c.checker import MODEL_MANIFEST,require

ROOT=Path(__file__).resolve().parent
LOCK=ROOT/"freeze.json"
RUNNERS=(
    "../phase3c/checker.py","../phase3c/arithmetic.py","../phase3c/propose.py","../phase3c/exhaustive.cpp",
    "../phase3c/exhaustive.py","../phase3d/compare.cpp","../phase3d/coeff.py","../phase3d/engine.py",
    "../phase3d/tables.py","../phase3d/layout.py","../phase3d/domains.py","../phase3d/real.py",
    "../phase3d/real_dp.py","../phase3d/real_refine.py","../phase3d/margins.py","../phase3d/margins.cpp",
    "../../gross_reproduction/proofs/cubic.py","../../gross_reproduction/scripts/train.py",
    "../../gross_reproduction/scripts/extract.py","../../gross_reproduction/models/4-64.json",
    "../../gross_reproduction/upstream/code/notebooks_jason/max_of_4_seeds.txt",
    "../PROOFS.md","../PROTOCOL.md","../phase3d/METHODS.md","../phase3d/results/summary.json",
    "../phase3d/results/tail.json","PROOFS.md","PHASE3E.md","COST.md","windows.cpp")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def seeds():
    # This reproduces the existing training code's deterministic random seed derivation.
    def reseed(s,tag):
        raw=json.dumps([s,tag],separators=(",",":")).encode()
        return int.from_bytes(b"\0"+md5(raw).digest()[:3],"little")

    def derived(s):
        data=reseed(s,"dataset_seed")
        return dict(model=reseed(s,"model"),dataset=data,train=reseed(data,"train"),test=reseed(data,"test"))

    manifest=ROOT/"../../gross_reproduction/models/4-64.json"
    require(digest(manifest)==MODEL_MANIFEST,"unexpected weight index")
    public=sorted(map(int,json.loads(manifest.read_bytes())["models"]))
    development=[123,17194,1951]
    planned=list(range(50001,50033))
    prior=set(public)|{124,125}
    require(len(public)==151 and set(development)<=prior and not prior.intersection(planned),"cohort")
    locked={str(s):derived(s) for s in planned}
    old={t for s in prior for t in derived(s).values()}
    new=[t for fields in locked.values() for t in fields.values()]
    require(not old.intersection(new) and len(set(new))==128,"seed collision")
    return dict(development=development,official=public,official_excluding_development=sorted(set(public)-set(development)),
                prospective=planned,prospective_derived=locked)


def inventory():
    names=sorted(set(RUNNERS)|{p.name for p in ROOT.glob("*.py")})
    return {n:digest(ROOT/n) for n in names}


def config():
    return dict(version="3D.2-v1",graph="F, binary32 RN-even, gradual, left-to-right, separate multiply and add",
                K=4,V=64,d=32,fraction_bits=44,proof_bits=40,gate_ticks44=-(1<<32),
                policies=["middle","signal"],levels=[0,1,2,3,4],sibling_window_caps=[4096,16384,32768],
                trigger="unresolved F4 rivals only", prior="F4 only, first cut then four midpoint rounds",
                primary="signal vs middle with H, signal with H vs signal F4",
                low_margin_open_closed=["0","0.01"],budget_seconds=300,budget_bytes=4*1024**3,
                per_model_threads=1,bootstrap_seed=20261222,resamples=10000,cohorts=seeds())


def environment():
    return dict(python=platform.python_version(),platform=platform.platform(),
                packages={p:metadata.version(p) for p in ("numpy","psutil","torch")},
                compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0])


def evidence():
    return {p.name:digest(p) for p in sorted((ROOT/"results").iterdir()) if p.is_file()}


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--create",action="store_true")
    if args.parse_args().create:
        snapshot=dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      config=config(),environment=environment(),sources=inventory(),development_evidence=evidence())
        with LOCK.open("x",encoding="utf8",newline="\n") as f:
            json.dump(snapshot,f,indent=2)
            f.write("\n")
    check=json.loads(LOCK.read_bytes())
    require(check["sources"]==inventory() and check["config"]==config(),"frozen algorithm or protocol changed")
    require(check["development_evidence"]==evidence(),"development artifacts changed")
    print("v1 snapshot OK",check["created_utc"],len(check["sources"]),"sources,",
          len(check["development_evidence"]),"evidence files; sha256",digest(LOCK))
    print("environment matches:",check["environment"]==environment())
