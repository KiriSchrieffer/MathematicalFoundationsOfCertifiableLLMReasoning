"""Post-hoc file-access challenge on full K4 panels. No label archives in the worker interface."""
from ..trial import config as cfg
from ..trial.config import ROOT,OUT,read,require,signature,wire,write,decode_weight
from ..scripts import historical
from ..fast import engine,packet
from .. import pipeline as graph
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,argparse,gzip,psutil,os


def derive(raw,front,fast):
    key=sha256(raw).hexdigest()
    w=decode_weight(raw,"4-64")
    state=graph.stage(w,front)
    first,_=graph.new_packet(w,state)
    binary=wire(first)
    proof=graph.replay(w,state,first,first["rule"])
    del first,state
    src=engine.prepare(fast,w)
    tag=packet.meta(src,key)
    relations,_=packet.producer(src)
    v=packet.encode(tag,relations)
    del relations,src,w
    again=decode_weight(raw,"4-64")
    model=engine.prepare(fast,again)
    replayed=packet.decode(v,packet.meta(model,key))
    accepted=packet.replay(model,replayed)
    ids=packet.materialize(model,replayed,accepted)
    require(proof["claimed"]<=accepted["proved"]<=proof["ceiling"],"intersection")
    return dict(archive=key,weights=signature(again),front=sha256(binary).hexdigest(),
          sparse=sha256(v).hexdigest(),excluded=sha256(ids).hexdigest(),positive=accepted["proved"],
          loss=accepted["refuted"],ties=accepted["ties"],prior=proof["claimed"],upper=proof["ceiling"])


def worker(batch,cpu):
    psutil.Process().cpu_affinity([cpu])
    armed=False
    trips=[]
    def deny(action,args):
        if armed and action in ("open","os.listdir","os.scandir","subprocess.Popen","socket.connect"):
            trips.append([action,str(args[0]) if args else ""])
            raise RuntimeError("unexpected external request "+str(trips[-1]))
    decode_weight(batch[0],"4-64")  # initialize NumPy archive reader before enforcing the test
    sys.addaudithook(deny)
    # Compile trusted project sources first. No seed, sample ID or previous proof is passed to derive.
    rows=[]
    with graph.acc.build() as front,engine.build(standalone=True,columns=True,gate=True) as fast:
        armed=True
        try:
            for raw in batch:rows.append(derive(raw,front,fast))
        finally:armed=False
    require(not trips,"data reference")
    return rows


def bundles(test):
    entries=[]
    for p,seed in historical.paths():
        path=cfg.GROSS/"models"/f"4-64-{seed}.npz" if p=="official" else cfg.OLD/"results"/p/str(seed)/"model.npz"
        entries.append((p,seed,path))
    for e in read(cfg.LOCK)["protocol"]["enrollment"]["ordered"]:
        if e["shape"]=="4-64":
            entries.append(("main",e["seed"],OUT/"training"/"4-64"/str(e["seed"])/"model.npz"))
    if test:entries=[next(z for z in entries if z[0]==p) for p in ("official","prospective","main")]
    return entries


def compare(test):
    order=bundles(test)
    raw=[z.read_bytes() for _,_,z in order]
    mixed=sorted(raw,key=lambda value:sha256(value).digest())
    cores=[10,12,15,19]
    rows={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(worker,mixed[i::len(cores)],cpu)
              for i,cpu in enumerate(cores) if i<len(mixed)]
        for job in jobs:
            for row in job.result():
                require(row["archive"] not in rows,"duplicate")
                rows[row["archive"]]=row
    require(len(rows)==len(raw),"incomplete generation")
    seal=signature(sorted(rows.values(),key=lambda x:x["archive"]))
    # Only the controller now consults previously sealed outputs.
    result=[]
    for (cohort,seed,path),source in zip(order,raw,strict=True):
        row=rows[sha256(source).hexdigest()]
        if cohort=="main":
            p=OUT/"proof"/"4-64"/str(seed)
            a=p/"original"/"frontier.gz"
            b=p/"sparse"/"gate.gz"
            expected=read(OUT/"timing"/"4-64"/str(seed)/"closed.json")["ids"]
        else:
            a=ROOT/"results"/"historical_v2"/cohort/str(seed)/"frontier.json.gz"
            p=ROOT/"results"/"paired_v1"/cohort/str(seed)
            b=p/"initial.gz"
            expected=read(p/"seal.json")
            expected=expected["negative_digest"]
        require(sha256(gzip.decompress(a.read_bytes())).hexdigest()==row["front"],"front proof")
        require(sha256(gzip.decompress(b.read_bytes())).hexdigest()==row["sparse"],"sparse proof")
        require(expected==row["excluded"],"negative identifiers")
        result.append(dict(cohort=cohort,seed=seed,**row))
    return dict(cases=result,seal=seal,models=len(rows),unplanned_python_io=0,
         counts={k:sum(t[k] for t in result) for k in ("positive","loss","ties","prior","upper")})


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--save",action="store_true")
    opt=cli.parse_args()
    checks=compare(opt.smoke)
    path=Path(__file__).with_name("anonymous.json")
    if not opt.smoke:
        if opt.save:write(path,wire(checks))
        else:require(path.read_bytes()==wire(checks),"regeneration drift")
    print(checks["models"],checks["seal"],checks["counts"])
