"""Untrusted issuer. Use check.py in a fresh process for acceptance."""
from .issuer.emit import Network
from .issuer.base import tools,Proposal
from .issuer.refine import optimizer,issue_extensions,Budget
from pathlib import Path
import argparse,json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("weights",type=Path)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--soft",action="store_true",help="withhold some positive and reverse evidence")
    parser.add_argument("--extra",nargs="+",choices=("trace","sufficient","min","sym","all"))
    args=parser.parse_args()
    net=Network(args.weights)
    with tools() as shared:
        p=Proposal(net,shared,args.soft).run(args.directory/"interval.bnd")
        info=dict(status="ISSUED_NOT_VERIFIED",weight=net.raw,binding=p.sha,bytes=p.size)
        if args.extra:
            try:
                with optimizer() as ctl:
                    extra=issue_extensions(p,ctl,args.directory,tuple(dict.fromkeys(args.extra)))
                info.update(extensions={k:v["sha"] for k,v in extra.items()},work=p.issuer_extra)
            except Budget as exc:
                print(json.dumps(dict(**info,recovery="UNSUPPORTED",reason=str(exc))))
                raise SystemExit(3)
        print(json.dumps(info))


if __name__=="__main__":main()
