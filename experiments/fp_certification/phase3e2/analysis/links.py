"""Check markdown destinations and parse every Python source without writing bytecode."""
from pathlib import Path
from urllib.parse import unquote
import re,sys
from ..trial.config import ROOT,require

PATTERN=re.compile(r'(?<!!)\[(?:[^\[\]\n]|\[[^\]\n]+\])*\]\((<[^>\n]*>|[^()\n]*?(?:\([^()\n]*\)[^()\n]*)*)\)')


def run():
    counts=dict(docs=0,files=0,local=0,external=0)
    errors=[]
    for p in sorted(ROOT.rglob("*.md")):
        counts["docs"]+=1
        for n,line in enumerate(p.read_text("utf8").splitlines(),1):
            for md in PATTERN.finditer(line):
                path=md.group(1).strip().strip("<>")
                if path.startswith(("http:","https:","mailto:")):
                    counts["external"]+=1
                    continue
                path=unquote(path.split("#",1)[0]).strip()
                if not path:continue
                counts["local"]+=1
                if not (p.parent/path).exists():errors.append([p.relative_to(ROOT).as_posix(),n,path])
    for p in sorted(ROOT.rglob("*.py")):
        compile(p.read_bytes(),str(p),"exec")
        counts["files"]+=1
    print(counts)
    for err in errors:print(*err)
    require(not errors,"unresolved relative links")


if __name__=="__main__":run()
