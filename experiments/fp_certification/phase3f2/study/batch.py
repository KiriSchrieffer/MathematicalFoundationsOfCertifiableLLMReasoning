"""Orchestrate fresh producing or checking processes. No model labels."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,json,subprocess,sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
PHASE=HERE.parent


def put(file,obj,save):
    content=json.dumps(obj,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n"
    if file.exists():
        if file.read_bytes()!=content:raise ValueError("drift "+str(file))
    elif save:
        with file.open("xb") as f:f.write(content)
    else:raise ValueError("missing audit file "+str(file))


def one(work):
    role,cpu,jobs=work
    cmd=[sys.executable,"-I","-B",str(HERE/"worker.py"),role,str(cpu)]
    proc=subprocess.run(cmd,input=json.dumps(jobs).encode("ascii"),capture_output=True)
    if proc.returncode:
        raise RuntimeError((role,cpu,proc.returncode,proc.stderr.decode(errors="replace")[-2200:]))
    facts=[json.loads(x) for x in proc.stdout.splitlines()]
    if len(facts)!=len(jobs)+1:raise ValueError("worker output")
    return facts[:-1],facts[-1]


def run(role,workers,sample,save):
    jobs=json.loads((HERE/"models.json").read_bytes())
    if role in ("refine","supplements"):jobs=[j for j in jobs if j["shape"][0]<=5]
    if sample:
        if save:raise ValueError("partial run")
        jobs=[j for j in jobs if j["seed"] in sample]
    if not jobs:raise ValueError("empty roster")
    need={"check":"issue","refine":"check","supplements":"refine"}.get(role)
    if need and not sample and not (HERE/(need+".json")).exists():raise ValueError("finish "+need+" first")
    workers=min(workers,len(jobs))
    start=perf_counter()
    results=[]
    paths=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks=[pool.submit(one,(role,i,jobs[i::workers])) for i in range(workers)]
        for fut in as_completed(tasks):
            rows,last=fut.result()
            results+=rows
            paths.append(last)
            print(role,len(results),"/",len(jobs),flush=True)
    wall=perf_counter()-start
    results.sort(key=lambda r:r["result"]["seed"])
    rows=[t.pop("result") for t in results]
    if [x["seed"] for x in rows]!=[x["seed"] for x in jobs]:raise ValueError("wrong roster")
    if need and not sample:
        old={k["seed"]:k for k in json.loads((HERE/(need+".json")).read_bytes())}
        for r in rows:
            if r["seed"] not in old or old[r["seed"]]!={k:x for k,x in r.items() if k!="extensions" or role!="refine"}:
                raise ValueError(("producer and checker differ",r["seed"]))
    print(role,round(wall,2),"s",sum(x["bytes"] for x in rows),"base bytes",
          max(x["peak"] for x in results),"peak",flush=True)
    if sample:return
    put(HERE/(role+".json"),rows,save)
    audit=HERE/(role+"_resources.json")
    if save and not audit.exists():
        put(audit,dict(wall=wall,role=role,workers=workers,paths=sorted(paths,key=lambda s:s["batch"]),
                runs=[dict(seed=x["seed"],**timing) for x,timing in zip(rows,results,strict=True)]),save)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("role",choices=("issue","check","refine","supplements"))
    ap.add_argument("--workers",type=int,choices=range(1,5),default=4)
    ap.add_argument("--sample",type=int,nargs="+")
    ap.add_argument("--save",action="store_true")
    config=ap.parse_args()
    run(config.role,config.workers,config.sample,config.save)
