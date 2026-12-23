"""E1. Write in one process, then check 961 instances in a separate process."""
from pathlib import Path
from hashlib import sha256
import argparse,json,subprocess,sys,tempfile

HERE=Path(__file__).resolve().parents[1]


def generate(folder):
    from ..issuer.matching import example
    index=[]
    for m in range(2,63):
        for s in range(1,m//2+1):
            raw,proof=example(folder/f"{m}_{s}",m,s)
            index.append([m,s,raw,proof])
    (folder/"spec.json").write_text(json.dumps(index),encoding="ascii")


def audit(folder):
    # No imports of the generator or earlier project phases.
    sys.path.insert(0,str(HERE))
    from rankcheck.matching import check_matching
    from rankcheck.native import runtime
    rows=json.loads((folder/"spec.json").read_bytes())
    summary=dict(models=0,words=0,adverse=0,budgets=0,rank=0,tie=0,axis=0)
    ledger=sha256()
    with runtime() as rt:
        for m,s,digest,token in rows:
            p=folder/f"{m}_{s}"
            data=check_matching(p/"model.f32",p/"pair.t3",digest,rt)
            if data["sha"]!=token or data["true_count"]!=m*m-s:raise ValueError("scope changed")
            summary["models"]+=1
            summary["words"]+=m*m
            summary["adverse"]+=s
            summary["budgets"]+=2*s+1
            summary["rank" if m>4*s else "tie" if m==4*s else "axis"]+=1
            ledger.update(json.dumps(data,sort_keys=True,separators=(",",":")).encode("ascii"))
    if len(rows)!=961:raise ValueError("template roster")
    print(json.dumps(dict(summary=summary,sha=ledger.hexdigest())))


def run(save):
    from .batch import put
    from ..issuer.emit import put as store
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)
        generate(p)
        result=subprocess.run([sys.executable,"-I","-B",str(Path(__file__).resolve()),"--audit",str(p)],
                              check=True,capture_output=True)
        doc=json.loads(result.stdout)
        put(HERE/"study/templates.json",doc,save)
        for m,s in ((4,2),(8,2),(9,2),(62,31)):
            d=p/f"{m}_{s}"
            for fname in ("model.f32","pair.t3"):
                path=HERE/f"examples/pair-{m}-{s}"/fname
                if not save and not path.is_file():raise FileNotFoundError(path)
                store(path,(d/fname).read_bytes())
        print(doc)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--save",action="store_true")
    parser.add_argument("--audit",type=Path)
    args=parser.parse_args()
    if args.audit:audit(args.audit)
    else:run(args.save)
