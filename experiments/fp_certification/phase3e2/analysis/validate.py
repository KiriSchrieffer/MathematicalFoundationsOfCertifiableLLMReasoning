"""Read-only checks on existing research records. Does not start training or time trials."""
from ..trial.config import ROOT,require,wire,write
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import argparse
import os
import sys
import subprocess
import psutil

PREFIX="experiments.fp_certification.phase3e2."
GROUPS={
 "sources":["@experiments.fp_certification.phase3d2.lock","@experiments.fp_certification.phase3e.manifest",
            "scripts.restore","trial.freeze","information.supplement","rounding.study","perturb.study",
            "residue.study","pairing.study","pairing.repair","weighted_trial.experiment"],
 "main":["scripts.rollup","analysis.paired_report","scale.summary --full",
         "exhaustive.summary","trial.metrics --before-timing","trial.metrics","analysis.atlas","analysis.atlas_test"],
 "other":["information.summary","information.summary --new","guard.aggregate","guard.aggregate --new",
          "rounding.report","rounding.report --new","perturb.report_v2 --scope history",
          "perturb.report_v2 --scope extra","pairing.repair --boundary","pairing.report --scope restored",
          "pairing.report --scope validation","weighted_trial.summary --pilot","weighted_trial.summary"],
 "math":["@unittest "+PREFIX+"tests.test_matrix","information.audit","information.gain",
         "information.weighted_check","residue.stress","pairing.tests","weighted_trial.small","numerics.check_bundle"],
 "final":["residue.summary --scope development","residue.summary --scope test","analysis.cohorts"],
}


def run(which,save):
    psutil.Process().cpu_affinity([14])
    records=[]
    for entry in GROUPS[which]:
        name=entry[1:] if entry.startswith("@") else PREFIX+entry
        args=[sys.executable,"-B","-m",*name.split()]
        start=perf_counter()
        job=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=ROOT.parents[2])
        duration=perf_counter()-start
        text=job.stdout.decode("utf-8",errors="replace").strip()
        print(name,job.returncode,round(duration,1),flush=True)
        if job.returncode:
            print(text[-1600:],flush=True)
            raise RuntimeError("failed: "+name)
        records.append(dict(module=name,exit=job.returncode,output_bytes=len(job.stdout),
                       sha256=sha256(job.stdout).hexdigest(),seconds=duration,
                       excerpt=text[-360:]))
    if save:
        write(ROOT/"logs"/("validation_"+which+".json"),wire(records))
    print("completed",which,len(records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=tuple(GROUPS))
    p.add_argument("--save",action="store_true")
    a=p.parse_args()
    run(a.group,a.save)
