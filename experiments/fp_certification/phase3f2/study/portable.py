"""Deterministic offline checker bundle. Re-run CLI examples outside the repository."""
from .batch import PHASE,HERE,put
from .seal import check,sha,bind
from pathlib import Path
from tempfile import TemporaryDirectory
import io,json,subprocess,sys,zipfile


def contents():
    for name in ("check.py","pack.py","USE.md"):
        yield name,(PHASE/name).read_bytes()
    for path in sorted((PHASE/"rankcheck").glob("*")):
        if path.suffix in (".py",".cpp"):yield "rankcheck/"+path.name,path.read_bytes()
    for tag in ["62004","62014","62017","tiny","directed","pair-9-2"]:
        folder=PHASE/("corpus" if tag.isdigit() else "examples")/tag
        for path in sorted(folder.iterdir()):
            if path.suffix in (".f32",".bnd",".x",".t3"):
                yield f"examples/{tag}/{path.name}",path.read_bytes()


def archive():
    raw=io.BytesIO()
    members=dict(contents())
    manifest="".join(sha(data)+"  "+key+"\n" for key,data in sorted(members.items()))
    members["SHA256SUMS.txt"]=manifest.encode()
    with zipfile.ZipFile(raw,"w") as z:
        for key,data in sorted(members.items()):
            stamp=zipfile.ZipInfo("FC2-checker/"+key,(2026,12,23,0,0,0))
            stamp.compress_type=zipfile.ZIP_DEFLATED
            stamp.create_system=3
            stamp.external_attr=0o100644<<16
            z.writestr(stamp,data)
    return raw.getvalue(),members


LAUNCH=r"""
import sys,pathlib,runpy
outside=pathlib.Path(sys.argv.pop(1)).resolve()
def guard(event,params):
    if event=="open" and isinstance(params[0],str):
        loc=pathlib.Path(params[0]).resolve()
        if loc.is_relative_to(outside):raise PermissionError("forbidden project input")
sys.addaudithook(guard)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name="__main__")
"""


def run(save):
    bind(False)
    package,members=archive()
    path=PHASE/"FC2-checker.zip"
    if save and not path.exists():
        with path.open("xb") as stream:stream.write(package)
    check(path.read_bytes()==package,"bundle content changed")
    out=[]
    with TemporaryDirectory() as tmp:
        target=Path(tmp)/"FC2-checker"
        with zipfile.ZipFile(io.BytesIO(package)) as z:
            check(z.testzip() is None,"zip")
            for name,blob in members.items():
                dst=target/name
                check(dst.resolve().is_relative_to(target.resolve()) and
                      z.read("FC2-checker/"+name)==blob,"unexpected member")
                dst.parent.mkdir(exist_ok=True,parents=True)
                dst.write_bytes(blob)
        def launch(args,code=0):
            cmd=[sys.executable,"-I","-B","-c",LAUNCH,str(PHASE.parents[2]),*args]
            p=subprocess.run(cmd,cwd=target,capture_output=True,timeout=90)
            if p.returncode!=code:raise RuntimeError((p.returncode,p.stdout[-350:],p.stderr[-600:]))
            return json.loads(p.stdout)
        def check_instance(case,mode,other=(),expected_code=0,extension=None):
            key="examples/"+case+"/"
            pin=sha(members[key+"model.f32"])
            cmd=["check.py",key+"model.f32",key+("pair.t3" if mode=="matching" else "interval.bnd"),
                 "--expect",pin,"--require",mode]
            if mode not in ("bounds","matching"):
                cmd+=["--extension",key+(extension or mode+".x")]
            result=launch([*cmd,*other],expected_code)
            check((result["status"]=="ACCEPT")== (expected_code==0),"exit status")
            out.append(dict(case=case,mode=mode,status=result["status"],
               witness=result.get("example"),total=result.get("shared_cut_budget"),
               minimum=result.get("minimum_points")))
            return result
        result=check_instance("62004","min",["--root","0","13","2","--budget","2",
                            "--negative","0","12","--total","32"])
        check(result["example"]["optimum"]==864 and result["minimum_points"]==1 and
              result["actual_gap"]==0 and result["simultaneous_gap"]==157216 and
              result["shared_cut_budget"]["lower"]==result["shared_cut_budget"]["upper"]==1055009626,
              "worked example")
        check_instance("62014","all")
        check_instance("62017","trace")
        check_instance("62017","sym")
        check_instance("tiny","sufficient")
        check_instance("directed","bounds",["--root","3","3","2","--budget","2"])
        pair=check_instance("pair-9-2","matching")
        check(pair["rank"]==[0,65,69,70,71] and pair["axis"]==[0,63,77,77,79],"T3")
        check_instance("62014","all",expected_code=2,extension="min.x")
        check_instance("tiny","min",expected_code=2,extension="sufficient.x")
        input_bits=members["examples/62004/model.f32"]
        (target/"flat.bin").write_bytes(input_bits[16:])
        packed=launch(["pack.py","flat.bin","roundtrip.f32","--flat","5","64","32"])
        check((target/"roundtrip.f32").read_bytes()==input_bits and packed["raw"]==sha(input_bits),"flat conversion")
    facts=dict(files=len(members),sha=sha(package),bytes=len(package),scenarios=out)
    put(HERE/"portable.json",facts,save)
    print(facts["sha"],len(members),len(package),[x["status"] for x in out])


if __name__=="__main__":run("--save" in sys.argv)
