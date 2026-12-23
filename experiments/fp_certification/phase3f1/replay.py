"""Replay 3F.1 from the repository root without writing to prior archives."""
import argparse,subprocess,sys
from .base import run_binary,ROOT


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,choices=range(1,9),default=4)
    p.add_argument("--save",action="store_true",help="Create missing audit records only, never overwrite.")
    p.add_argument("--section",choices=("finite","numeric","whole","all"),default="all")
    args=p.parse_args()
    def call(name):
        print("checking",name,flush=True)
        cmd=[sys.executable,"-B","-m",__package__+"."+name]
        if name in ("panel","bridge","complement"):cmd+=["--workers",str(args.workers)]
        if args.save:cmd.append("--save")
        raw=subprocess.run(cmd,cwd=ROOT.parents[2],capture_output=True)
        if raw.returncode:
            print(raw.stdout[-1024:].decode(errors="replace"),file=sys.stderr)
            print(raw.stderr.decode(errors="replace"),file=sys.stderr)
            raise SystemExit(raw.returncode)
        print(name,"matched",flush=True)
    if args.section in ("finite","all"):
        for name in ("finite","upgrade","geometry"):run_binary(name,args.save)
        for name in ("boundaries","stress","information","check_curves"):call(name)
    if args.section in ("numeric","all"):
        for name in ("constants","templates","residuals","point_truth","attacks_fp","recovery","census","measure"):
            call(name)
    if args.section in ("whole","all"):
        for name in ("panel","bridge","complement"):call(name)
    print("complete:",args.section,flush=True)


if __name__=="__main__":main()
