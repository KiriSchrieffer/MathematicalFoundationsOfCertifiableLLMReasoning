"""Historical development checks for confirm-1. No held-out queue is loaded."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import psutil

from ...phase3c.checker import load_official, require
from .. import accelerated, pipeline
from . import confirm


HERE=Path(__file__).resolve().parent


def run():
    probes=[]
    inputs={n:sha256((HERE/n).read_bytes()).hexdigest() for n in
            ("confirm.py","confirm_check.py","frontier.py","sequence.py","sandwich.py","pilot_confirm.py")}
    with accelerated.build() as lib:
        for seed in (123,1951):
            w=load_official(seed)
            header,start,edge,*_=pipeline.stage(w,lib)
            answer=confirm.run(w,start,edge)
            require(json.loads(json.dumps(answer,allow_nan=False))==answer,"JSON type drift")
            require(header["accepted"]==answer["global_coverage"]["stage_prior"],"baseline")
            old=json.loads((HERE/"results"/"retrospective"/f"official-{seed}.json").read_bytes())
            tally=old["geometry"]["totals"]
            require(answer["global_coverage"]["additional_from_stage"]==tally["support"] and
                    answer["geometry"]["two"]==tally["two"] and
                    answer["geometry"]["envelope_exact"]==tally["envelope_exact"],"historical support mismatch")
            for k in range(1,5):
                for policy,previous in (("competitive","stream"),("lower","lower")):
                    require(answer["by_root"]["two"]["curves"][policy][k]==tally[f"{previous}_{k}"],
                            "earlier budget mismatch")
            probes.append(dict(seed=seed,result=answer))
            print(seed,answer["global_coverage"],answer["seconds"],flush=True)
    return dict(sources=inputs,cohort="Only previously explored 4-64 official weights",models=probes)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--cpu",type=int,nargs="+")
    args=ap.parse_args()
    if args.cpu:
        psutil.Process().cpu_affinity(args.cpu)
    results=run()
    path=HERE/"results"/"confirm_pilot.json"
    if args.write:
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(results,f,indent=2,allow_nan=False)
            f.write("\n")
    before=json.loads(path.read_bytes())
    for data in (before,results):
        for item in data["models"]:
            item["result"].pop("seconds")
    require(before==results,"reported capacity differs")
