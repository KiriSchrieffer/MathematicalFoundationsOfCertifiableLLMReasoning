"""Certificate of a uniform bound over all cut vectors, by summing independent per-root gaps."""
from .base import (OUT,HERE,BUDGETS,SHAPES,cohort,wire,h,csv_bytes,need,endpoints,
                   archive,os,ct,shutil,tempfile,Path,subprocess,comb,np)
from functools import lru_cache
from contextlib import contextmanager
from hashlib import sha256
from statistics import median
import gzip,json,psutil,sys


@contextmanager
def engine():
    with tempfile.TemporaryDirectory() as d:
        win=os.name=="nt"
        dest=Path(d)/("curve.dll" if win else "curve.so")
        subprocess.run([shutil.which("g++"),"-std=c++17","-O3","-Wall","-Wextra","-shared",
                        "-static" if win else "-fPIC",str(HERE/"curve.cpp"),"-o",str(dest)],check=True)
        lib=ct.CDLL(str(dest))
        lib.bids.argtypes=[ct.c_int,ct.c_int,ct.c_char_p,np.ctypeslib.ndpointer(dtype=np.uint64)]
        lib.bids.restype=ct.c_int
        @lru_cache(12000)
        def calc(m,n,p):
            need(0<len(p)<=m and list(p)==sorted(set(p)) and 1<=p[0]<=p[-1]<=m,"ranks")
            arr=bytearray(m)
            for i in p:arr[i-1]=1
            answer=np.empty((m,2),np.uint64)
            need(lib.bids(m,n,bytes(arr),answer)==0,"opposite recurrences")
            curve=tuple(x+(y<<64) for x,y in answer.tolist())
            need([curve[min(b,m-1)] for b in (0,1,2,m)]==endpoints(p,m,[z**n for z in range(m+1)]),"closed form")
            return curve
        def scores(m,n,p):return calc(m,n,tuple(p)) if p else (0,)*m
        try:yield scores
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)


def challenge(scores):
    counts=0
    for m in range(1,9):
        for n in (1,2,3,5,9,19):
            for word in range(1<<m):
                expected=[0]*m
                for pattern in range(1<<m):
                    if any((pattern>>j).bit_count()>(word>>j).bit_count() for j in range(m)):continue
                    cuts=((pattern^(pattern>>1))&((1<<(m-1))-1)).bit_count()
                    mass=sum((i+1)**n-i**n for i in range(m) if pattern>>i&1)
                    expected[cuts]=max(expected[cuts],mass)
                for b in range(1,m):expected[b]=max(expected[b],expected[b-1])
                p=[i+1 for i in range(m) if word>>i&1]
                need(tuple(expected)==scores(m,n,p),"literal budgets")
                counts+=1
    return counts


def verify(e,scores):
    seed=e["seed"]
    proof=(OUT/"bracket"/"models"/(str(seed)+".json")).read_bytes()
    first=json.loads(proof)
    payload=gzip.decompress((OUT/"profiles"/(str(seed)+".gz")).read_bytes())
    saved=json.loads(payload)
    need(saved["sha"]==h(proof),"cap profiles")
    k,v=map(int,e["shape"].split("-"))
    bmax=v-2
    base=saved["n0"]
    per=[base]*(bmax+1)
    epsilon=base
    paid=0
    arg={}
    checksum=sha256()
    single_max=0
    for q,m,n,flag,u,*candidates in saved["roots"]:
        mult=comb(k-1,n)
        left=[scores(m,n,p) for p in candidates]
        lo=list(map(max,zip(*left,strict=True)))
        hi=list(scores(m,n,u))
        if flag:hi[0]=0
        gap=[mult*(s-t) for s,t in zip(hi,lo,strict=True)]
        need(min(gap)>=0 and gap[-1]>0,"profile inconsistency")
        top=max(gap)
        pivot=gap.index(top)
        paid+=pivot
        if top>single_max:
            arg=dict(root=[q,m,n],cuts=pivot,gap=top)
            single_max=top
        epsilon+=top
        for b in range(bmax+1):per[b]+=gap[min(b,m-1)]
        checksum.update(wire([q,m,n,gap]))
    for label,b in zip(BUDGETS,(0,1,2,bmax)):
        need(per[b]==first["outer_upper_"+label]-first["primal_"+label],"endpoint agreement")
    need(max(per)<=epsilon<=v**k,"envelope")
    return dict(seed=seed,shape=e["shape"],weights=first["weights"],domain=v**k,epsilon=epsilon,
                same_budget=max(per),b_star=per.index(max(per)),arg_cost=paid,epsilon_pp=100*epsilon/v**k,
                uniform_pp=100*max(per)/v**k,profile_sha=h(payload),curve_sha=checksum.hexdigest()),dict(
                    seed=seed,uniform_gaps=per,largest_contributor=arg)


def run(save):
    cpus=psutil.Process().cpu_affinity()
    psutil.Process().cpu_affinity([cpus[-1]])
    dataset=cohort()
    with engine() as solver:
        count=challenge(solver)
        pairs=[verify(e,solver) for e in dataset]
    rows=[r for r,c in pairs]
    summary={}
    for name,size in SHAPES:
        group=[r for r in rows if r["shape"]==name]
        need(len(group)==size,"stratum")
        scores=[r["epsilon_pp"] for r in group]
        summary[name]=dict(n=size,zero=sum(x==0 for x in scores),mean_pp=sum(scores)/size,
            median_pp=median(scores),max_pp=max(scores),argmax=group[scores.index(max(scores))]["seed"],
            same_mean_pp=sum(t["uniform_pp"] for t in group)/size,
            same_max_pp=max(t["uniform_pp"] for t in group),
            within_one_hundredth=sum(t["epsilon"]*10000<=t["domain"] for t in group))
    publication=OUT/"all_budgets"
    archive(publication/"models.csv",csv_bytes(rows),save)
    archive(publication/"summary.json",wire(dict(literal=count,groups=summary)),save)
    archive(publication/"uniform.json",wire([c for r,c in pairs]),save)
    print(summary)


if __name__=="__main__":run("--save" in sys.argv)
