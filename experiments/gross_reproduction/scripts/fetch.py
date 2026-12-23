"""Read exact public Git blobs from the checked-in upstream tree indexes."""
from pathlib import Path
import concurrent.futures, hashlib, json, time
from urllib.request import urlopen
from urllib.parse import quote

def download(job):
    folder, path, dest = job
    root=json.loads(Path("upstream",folder+".json").read_bytes())
    i=next(x for x in root["tree"] if x["path"]==path)
    url="https://raw.githubusercontent.com/JasonGross/guarantees-based-mechanistic-interpretability-data/"+root["sha"]+"/"+quote(path)
    target=Path("data",dest)
    for attempt in range(4):
        try:
            if target.exists():
                raw=target.read_bytes()
            else:
                with urlopen(url, timeout=90) as f:
                    raw=f.read()
            assert len(raw)==i['size'] and hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()==i["sha"]
            if not target.exists(): target.write_bytes(raw)
            print(dest,root["sha"],i["sha"],hashlib.sha256(raw).hexdigest(),flush=True)
            return
        except Exception as exc:
            print(dest,repr(exc),flush=True)
            if attempt==3: raise
            time.sleep(2**attempt)

if __name__=="__main__":
    jobs=[]
    for k,v in [(4,64),(5,64),(10,64),(10,128),(20,64)]:
        suffix="_d_vocab_128" if v==128 else ""
        name=f"max_of_{k}"
        jobs.append((name+suffix+".py","train_or_load_model",f"{k}-{v}.db"))
        for kind in ("brute-force","cubic","subcubic","train"):
            jobs.append((name+"_all_models",f"all-models{suffix}-{kind}-values.csv",f"{k}-{v}-{kind}.csv"))
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(download,jobs))
