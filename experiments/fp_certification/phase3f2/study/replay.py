"""Run the FC2 audits in clean interpreters, using immutable recorded expectations."""
from pathlib import Path
import argparse,sys,subprocess,os


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",choices=range(1,5),type=int,default=4)
    p.add_argument("--part",choices=("base","extensions","stress","archive","all"),default="all")
    a=p.parse_args()
    def call(module,*args):
        print(module,*args,flush=True)
        env=os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"]="1"
        subprocess.run([sys.executable,"-B","-m",__package__+"."+module,*args],
                       cwd=Path(__file__).resolve().parents[4],check=True,env=env)
    if a.part in ("base","all"):
        call("stage")
        call("batch","issue","--workers",str(a.workers))
        call("batch","check","--workers",str(a.workers))
    if a.part in ("extensions","all"):
        call("batch","refine","--workers",str(a.workers))
        call("batch","supplements","--workers",str(a.workers))
    if a.part in ("stress","all"):
        for item in ("templates","controls","attacks","bit_sweep","point_attack","probes"):
            call(item)
    if a.part in ("archive","all"):
        call("seal")
        call("reference")
    print("matched:",a.part,flush=True)


if __name__=="__main__":main()
