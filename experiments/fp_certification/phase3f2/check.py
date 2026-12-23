"""Trusted CLI. Can run with this file and rankcheck/ only in a fresh directory."""
from pathlib import Path
import argparse,json,sys
if __name__=="__main__" and not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from rankcheck.api import verify
    from rankcheck.matching import check_matching
    from rankcheck.io import Rejected,Unsupported
    from rankcheck.rules import MODES
else:
    from .rankcheck.api import verify
    from .rankcheck.matching import check_matching
    from .rankcheck.io import Rejected,Unsupported
    from .rankcheck.rules import MODES


def main():
    cli=argparse.ArgumentParser(description="Check an FC2 proof from ordered FP32 weights. No label input.")
    cli.add_argument("weight")
    cli.add_argument("bounds")
    cli.add_argument("--expect",required=True,help="trusted external SHA-256 of model.f32")
    cli.add_argument("--require",choices=("bounds","matching",*MODES),default="bounds")
    cli.add_argument("--extension")
    cli.add_argument("--root",nargs=3,type=int,metavar=("QUERY","MAX","LOWS"))
    cli.add_argument("--budget",type=int,default=0)
    cli.add_argument("--negative",nargs="*",type=int,help="recover a whole, pure, or mixed negative at --root")
    cli.add_argument("--total",type=int,help="one shared structural allocation budget, 0..256")
    args=cli.parse_args()
    try:
        if args.require=="matching":
            if args.extension is not None or args.total is not None or args.root is not None or args.negative is not None or args.budget:
                raise Rejected("wrong options for matching scope")
            report=check_matching(args.weight,args.bounds,args.expect)
        else:
            report=verify(args.weight,args.bounds,expected=args.expect,extension=args.extension,
                    requirement=args.require,root=args.root,budget=args.budget,
                    support=args.negative,total=args.total)
        code=0
    except Rejected as exc:code,report=2,dict(status="REJECT",reason=str(exc)[:240])
    except Unsupported as exc:code,report=3,dict(status="UNSUPPORTED",reason=str(exc)[:240])
    except Exception as exc:code,report=4,dict(status="ERROR",reason=type(exc).__name__,detail=str(exc)[:180])
    print(json.dumps(report,ensure_ascii=True,sort_keys=True,allow_nan=False))
    raise SystemExit(code)


if __name__=="__main__":main()
