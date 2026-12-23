"""Bind actual packets after two isolated passes. Never read a historical label."""
from .batch import HERE,PHASE,put
from hashlib import sha256
import sys,json


def sha(buf):return sha256(buf).hexdigest()


def get(name):return json.loads((HERE/f"{name}.json").read_bytes())


def check(ok,msg):
    if not ok:raise ArithmeticError(msg)


def bind(save):
    index=get("models")
    full=get("check")
    small=get("supplements")
    check(len(index)==len(full)==208 and full==get("issue"),"two-way base")
    check(len(small)==128 and small==get("refine"),"two-way supplements")
    check([r["seed"] for r in index]==sorted(set(x["seed"] for x in index)),"model IDs")
    extras={z["seed"]:z for z in small}
    objects={}
    for ref,result in zip(index,full,strict=True):
        seed=ref["seed"]
        check(seed==result["seed"] and ref["raw"]==result["weight"],"weight binding")
        expected={"model.f32":(ref["bytes"],result["weight"]),
                  "interval.bnd":(result["bytes"],result["binding"])}
        if ref["shape"][0]<=5:
            row=extras.pop(seed)
            check({k:x for k,x in row.items() if k!="extensions"}==result,"staged base")
            ext=row["extensions"]
            check(set(ext)=={"trace","min","sym","all"},"strengths")
            for mode,x in ext.items():
                check(x["mode"]==mode and x["totals"][-2:]==ext["trace"]["totals"][-2:],"different optima")
                expected[mode+".x"]=(x["bytes"],x["sha"])
        for filename,(length,digest) in expected.items():
            key=f"{seed}/{filename}"
            buf=(PHASE/"corpus"/key).read_bytes()
            check(len(buf)==length and sha(buf)==digest,("packet changed",key))
            objects[key]=[length,digest]
    actual={p.relative_to(PHASE/"corpus").as_posix() for p in (PHASE/"corpus").rglob("*") if p.is_file()}
    check(not extras and set(objects)==actual and len(actual)==928,"wrong archive")
    inputs={name:sha((HERE/f"{name}.json").read_bytes()) for name in
            ("models","issue","check","refine","supplements")}
    put(HERE/"submission.json",dict(format="FC2.1",stage="Phase 3F.2",
        inputs=inputs,objects=objects,bytes=sum(t[0] for t in objects.values())),save)
    return sha((HERE/"submission.json").read_bytes())


if __name__=="__main__":print(bind("--save" in sys.argv))
