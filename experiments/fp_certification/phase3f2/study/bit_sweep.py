"""Every one-bit mutation of expanded Q evidence on two controls, with fresh seals."""
from .attacks import fixture,unframe,seal,Suite
from ..rankcheck.native import runtime
from ..rankcheck.io import Rejected,Unsupported,need
from .batch import HERE,put
from collections import Counter
import base64,zlib,sys


def run(save):
    summary={}
    with runtime() as rt:
        suite=Suite(rt)
        for name in ("directed","tiny"):
            frames=unframe(fixture(name,"interval.bnd"))
            stats=Counter()
            for q,source in enumerate(frames[1:-1]):
                initial=source[4]
                raw=bytearray(zlib.decompress(base64.b64decode(initial)))
                for bit in range(8*len(raw)):
                    i=bit//8
                    raw[i]^=1<<(bit%8)
                    source[4]=base64.b64encode(zlib.compress(raw,1)).decode("ascii")
                    proof=seal(frames)
                    try:suite.run(name,base=proof)
                    except (Rejected,Unsupported) as exc:stats[str(exc)]+=1
                    else:raise ValueError(("one bit accepted",name,q,i,bit%8))
                    raw[i]^=1<<(bit%8)
                source[4]=initial
            summary[name]=dict(total=sum(stats.values()),reason=dict(stats))
            need(not any("trailer" in x for x in stats),"metadata-only rejection")
            print(name,sum(stats.values()),flush=True)
    put(HERE/"bit_sweep.json",summary,save)


if __name__=="__main__":run("--save" in sys.argv)
