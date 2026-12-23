"""Every 3x5 obstruction set, plus mixed and flagged forests."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from random import Random
from . import solver,referee
from ..pairing.tests import relation
from ..trial.config import require,wire,write
import psutil,sys


def run():
    psutil.Process().cpu_affinity([14])
    tally=Counter()
    stream=sha256()
    rng=Random(230002)
    def one(shape,cases):
        a,b=shape
        table,rel=map(list,zip(*cases))
        where=[(rng.randrange(64-b+1),) for _ in table]
        tally["inputs"]+=len(table)*a*b
        tally["forests"]+=1
        for name in solver.ORDER:
            if name in ("Weighted","Uniform"):
                cost,packet,curve=solver.lines(table,where,shape,name)
                def verify(bill,blob):return referee.rows(shape,rel,table,where,name,blob,bill)
            else:
                cost,packet,curve=solver.grid(table,shape,name)
                def verify(bill,blob):return referee.grid(shape,table,rel,name,blob,bill)
            cost["trace"]=sha256(curve).hexdigest()
            explanation=verify(cost,packet)
            stream.update(packet)
            stream.update(wire({k:v for k,v in explanation.items() if type(v) is not float}))
            tally[name]+=1
            tally["tags"]+=cost.get("flagged",0)
            tally["checks"]+=explanation.get("checked",explanation.get("tests",0))
            if packet and tally["rejected"]<120:
                try:verify(cost,packet[:-1])
                except Exception:tally["rejected"]+=1
                else:raise ValueError("missing action accepted")
    for case in relation(3,5):one((3,5),[case])
    for shape in ((5,5),(8,8),(3,5)):
        a,b=shape
        for n in (1,2,6,18):
            for i in range(20):
                data=[]
                for j in range(n):
                    rows=[rng.randrange(1<<b) for _ in range(a)]
                    if not any(rows):rows[0]=1
                    t=[(x,tuple(0 if k==x else 20 for k in range(a)),
                             tuple(0 if v>>y&1 else 20 for y in range(b)))
                       for x,v in enumerate(rows) if v]
                    data.append((t,tuple(rows)))
                one(shape,data)
    return dict(tally=dict(tally),digest=stream.hexdigest())


if __name__=="__main__":
    p=Path(__file__).with_name("small.json")
    data=run()
    if "--save" in sys.argv:write(p,wire(data))
    else:require(p.read_bytes()==wire(data),"small-case drift")
    print(data)
