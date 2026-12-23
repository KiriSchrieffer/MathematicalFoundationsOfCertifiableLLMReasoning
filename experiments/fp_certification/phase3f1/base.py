"""Utilities for the 3F.1 audit. No imports from the programs under review."""
from pathlib import Path
import csv,gzip,hashlib,json,os,shutil,subprocess,tempfile
from functools import lru_cache

ROOT=Path(__file__).resolve().parent
F=ROOT.parent/"phase3f"
E=ROOT.parent/"phase3e2"
OUT=ROOT/"data"
ANCHORS={"phase3f":"b85f3c7f8cdbfa01dca997d650bf3f1e1a6cfc97676e717a77bd8dfebedef3ba",
         "phase3e2":"7295c1bd68f53028e0400899a5339b4dc6ce527c50af2facba353de150aad224"}


def need(test,msg):
    if not test:raise ArithmeticError(msg)


def sha(raw):return hashlib.sha256(raw).hexdigest()


@lru_cache(None)
def index(folder):
    file={"phase3f":"MANIFEST.json","phase3e2":"INVENTORY.json"}[folder.name]
    raw=(folder/file).read_bytes()
    need(sha(raw)==ANCHORS[folder.name],"changed source manifest")
    return json.loads(raw)["objects"]


def source(path):
    root=E if path.is_relative_to(E) else F
    data=path.read_bytes()
    need(index(root)[path.relative_to(root).as_posix()]==[len(data),sha(data)],str(path))
    return data


def records(key):
    raw=source(F/"results"/key)
    if key.endswith(".csv"):return list(csv.DictReader(raw.decode("utf8").splitlines()))
    return json.loads(gzip.decompress(raw) if key.endswith(".gz") else raw)


def wire(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2).encode()+b"\n"


def receipt(name,doc,save):
    path=OUT/name
    need(path.resolve().is_relative_to(OUT.resolve()),"destination")
    data=wire(doc)
    if path.exists():
        need(path.read_bytes()==data,("audit drift",name))
    elif save:
        OUT.mkdir(exist_ok=True)
        with path.open("xb") as fp:fp.write(data)
    else:raise FileNotFoundError(path)


def compile_cpp(work,name,libs=(),flags=()):
    ext=(".dll" if os.name=="nt" else ".so") if "-shared" in flags else (".exe" if os.name=="nt" else "")
    prog=Path(work)/(name+ext)
    driver=shutil.which(os.environ.get("CXX","g++"))
    need(bool(driver),"g++ required")
    cmd=[driver,"-std=c++17","-O3","-Wall","-Wextra","-Werror","-fno-fast-math","-ffp-contract=off",
         *flags,str(ROOT/(name+".cpp")),"-o",str(prog),*libs]
    if os.name=="nt":cmd+=["-static"]
    subprocess.run(cmd,check=True)
    return str(prog)


def run_binary(name,save,libs=(),flags=(),args=()):
    with tempfile.TemporaryDirectory() as temp:
        cmd=compile_cpp(temp,name,libs,flags)
        raw=subprocess.run([cmd,*map(str,args)],capture_output=True)
        if raw.returncode or raw.stderr:raise RuntimeError((raw.returncode,raw.stderr[:800],raw.stdout[-500:]))
        doc=json.loads(raw.stdout)
    receipt(name+".json",doc,save)
    print(name,doc.get("summary",{}),flush=True)
    return doc
