"""One-direction batch worker. Launch via Python -I -B in a new process."""
from pathlib import Path
from contextlib import ExitStack
from hashlib import sha256
from time import perf_counter,process_time
import argparse,os,json,sys

HERE=Path(__file__).resolve().parents[1]
HOME=HERE.parents[2]
CORPUS=HERE/"corpus"


def guard(role):
    """Instrument ordinary project reads. Does not enforce OS process isolation."""
    producer=role in ("issue","refine")
    paths=set()
    def check(event,args):
        if event!="open" or not isinstance(args[0],(bytes,str)):return
        path=Path(os.fsdecode(args[0]))
        if not path.is_absolute():path=Path.cwd()/path
        if not path.is_relative_to(HOME):return
        path=path.resolve()
        suffix=path.suffix
        if path.is_relative_to(CORPUS):
            name=path.name
            if name=="model.f32" or name=="interval.bnd" or name=="packet.tmp":pass
            elif role in ("refine","supplements") and name in ("trace.x","min.x","sym.x","all.x","sufficient.x"):pass
            else:raise PermissionError("blocked corpus access "+str(path))
            if not producer and args[2] & (os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_TRUNC):
                raise PermissionError("checker write")
            paths.add(path.relative_to(CORPUS).as_posix())
            return
        # Only code, never data or intermediate numeric tables. No legacy imports in the checker.
        if suffix in (".py",".pyc",".pyo",".cpp",".h"):
            if producer:
                if path.is_relative_to(HERE/"rankcheck") and not path.name.startswith(("__init__","rules")):
                    raise PermissionError("issuer read checker code")
                return
            if path.is_relative_to(HERE/"rankcheck"):return
        raise PermissionError("no archive or analysis access: "+str(path))
    sys.addaudithook(check)
    for blocked in [HERE.parent/"phase3e2/results/confirm_v1/proof/5-64/62004/failed.npy.gz",
                    HERE.parent/"phase3f/results/optimal/roots.gz",HERE.parent/"phase3f1/data/residuals.json"]:
        try:check("open",(str(blocked),"rb",os.O_RDONLY))
        except PermissionError:pass
        else:raise ValueError("guard disabled")
    return paths


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("issue","check","refine","supplements"))
    ap.add_argument("cpu",type=int)
    ns=ap.parse_args()
    for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[var]="1"
    import site
    sys.path.append(site.getusersitepackages())
    try:import psutil
    finally:sys.path.pop()
    p=psutil.Process()
    cpus=p.cpu_affinity()
    p.cpu_affinity([cpus[(ns.cpu*2)%len(cpus)]])
    jobs=json.loads(sys.stdin.buffer.read())
    paths=guard(ns.mode)
    start=perf_counter()
    with ExitStack() as stack:
        if ns.mode in ("issue","refine"):
            sys.path.insert(0,str(HOME))
            from experiments.fp_certification.phase3f2.issuer.base import Proposal,tools
            from experiments.fp_certification.phase3f2.issuer.emit import Network
            runtime=stack.enter_context(tools())
            if ns.mode=="refine":
                from experiments.fp_certification.phase3f2.issuer.refine import issue_extensions,optimizer
                opt=stack.enter_context(optimizer())
        else:
            sys.path.insert(0,str(HERE))
            from rankcheck.io import Weights
            from rankcheck.native import runtime as create
            from rankcheck.bounds import check_base
            runtime=stack.enter_context(create())
            if ns.mode=="supplements":
                from rankcheck.extensions import check_extension
        setup=perf_counter()-start
        maxbytes=0
        for plan in jobs:
            t=perf_counter()
            cpu=process_time()
            seed=plan["seed"]
            loc=CORPUS/str(seed)
            weight=loc/"model.f32"
            packet=loc/"interval.bnd"
            if ns.mode in ("issue","refine"):
                net=Network(weight)
                if net.raw!=plan["raw"]:raise ValueError("raw weight identity")
                model=Proposal(net,runtime).run(packet)
                obj=dict(seed=seed,weight=net.raw,binding=model.sha,bytes=model.size,
                         summary=model.summary,lo=model.lower,hi=model.upper)
                if ns.mode=="refine":
                    obj["extensions"]=issue_extensions(model,opt,loc)
            else:
                w=Weights(weight,expected=plan["raw"])
                model,b=check_base(w,packet,runtime)
                obj=dict(seed=seed,weight=w.sha,binding=b.sha,bytes=b.bytes,summary=b.summary()[1:12],
                         lo=b.lo,hi=b.hi)
                if ns.mode=="supplements":
                    obj["extensions"]={mode:check_extension(model,b,loc/(mode+".x"),mode)
                                       for mode in ("trace","min","sym","all")}
            mem=p.memory_info()
            maxbytes=max(maxbytes,getattr(mem,"peak_wset",mem.rss))
            record=dict(result=obj,seconds=perf_counter()-t,cpu=process_time()-cpu,peak=maxbytes,
                        setup=setup,worker=ns.cpu)
            if ns.mode=="refine":record["issuer_extra"]=model.issuer_extra
            if maxbytes>4*(1<<30) or record["seconds"]>1800:raise ValueError("resource limit")
            print(json.dumps(record,separators=(",",":"),allow_nan=False),flush=True)
            del model
    print(json.dumps(dict(files=len(paths),path_digest=sha256("\n".join(sorted(paths)).encode()).hexdigest(),
                          batch=ns.cpu)),flush=True)


if __name__=="__main__":main()
