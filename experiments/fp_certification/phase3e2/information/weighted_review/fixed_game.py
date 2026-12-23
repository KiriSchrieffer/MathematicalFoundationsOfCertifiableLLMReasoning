"""Exhaust explicit obstacle layouts, axis classes, legal replies and policy choices.

No model inputs; no dependency on the proposed allocation formula or on its solver.
The first stage computes minimax values from genuine filtered hidden-set histories.
Only the second stage compares them to the independent marker enumeration.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS",
            "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
import ctypes
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement,product
from pathlib import Path
from math import prod
import json
import numpy as np

HERE=Path(__file__).resolve().parent


def require(ok,why):
    if not ok:raise ValueError(why)


def affinity():
    if os.name=="nt":
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        kernel.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),
                                               ctypes.POINTER(ctypes.c_size_t)]
        current,available=ctypes.c_size_t(),ctypes.c_size_t()
        require(kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(),ctypes.byref(current),
                    ctypes.byref(available)) and current.value==1<<16,"CPU 16 required")
    else:require(os.sched_getaffinity(0)=={16},"CPU 16 required")


def store(name,result):
    path=HERE/name
    text=json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if path.exists():require(path.read_text(encoding="utf-8")==text,"result mismatch "+name)
    else:
        with path.open("x",encoding="utf-8",newline="\n") as f:f.write(text)


def bits(mask):
    while mask:
        atom=mask&-mask
        yield atom.bit_length()-1
        mask^=atom


@lru_cache(None)
def partitions(k,L):
    """Canonical labelled set partitions, without symmetry reduction on the input atoms."""
    def visit(seq):
        if len(seq)==k:
            if max(seq)>0:yield seq
        else:
            for t in range(min(L,max(seq)+2)):
                yield from visit(seq+(t,))
    return tuple(visit((0,)))


class Direct:
    def __init__(self,roots,L,weights):
        self.sizes=tuple(roots)
        self.L=L
        self.coords=[]
        self.roots=[]
        for shape in roots:
            start=len(self.coords)
            self.coords.extend(product(*(range(n) for n in shape)))
            self.roots.append(((1<<len(self.coords))-1)^((1<<start)-1))
        self.full=(1<<len(self.coords))-1
        self.hits=[sum(1<<obstacles for obstacles in range(self.full+1) if obstacles&region)
                   for region in range(self.full+1)]
        self.stats=Counter()
        self.singles=all(len(shape)==1 and shape[0]<=L for shape in roots)
        self.weights=np.asarray(weights,dtype=np.int32)
        require(len(self.coords)==self.weights.shape[1] and self.weights.min()>=0,"weight dimensions")
        self.mass=[self.weights[:,list(bits(z))].sum(axis=1,dtype=np.int32)
                   for z in range(self.full+1)]
        self.prior={}
        self.actions={}
        self.values={}

    def choices(self,leaf):
        if leaf not in self.actions:
            atoms=tuple(bits(leaf))
            options=set()
            for axis in range(len(self.coords[atoms[0]])):
                values=sorted(set(self.coords[t][axis] for t in atoms))
                for parts in partitions(len(values),self.L):
                    buckets=[0]*(1+max(parts))
                    for i in atoms:
                        j=parts[values.index(self.coords[i][axis])]
                        buckets[j]|=1<<i
                    options.add(tuple(sorted(buckets)))
            self.actions[leaf]=tuple(sorted(options))
            if self.singles and len(atoms)>1:
                self.prior[leaf]=self.mass[leaf]-self.weights[:,atoms].max(axis=1)
        return self.actions[leaf]

    def dp(self,active,possible):
        """All budgets, all labelled weight vectors, with explicit hidden hypotheses."""
        if (active,possible) in self.values:return self.values[active,possible]
        self.stats["states"]+=1
        area=sum(a.bit_count() for a in active)
        depth=area-len(active)
        current=self.mass[self.full^sum(active)]
        opt=np.broadcast_to(current,(depth+1,len(current))).copy()
        if depth==0:
            if self.singles:greedy=opt.copy()
            else:greedy=None
        else:
            greedy=np.full_like(opt,2**30) if self.singles else None
            for leaf in active:self.choices(leaf)
            if self.singles:
                best_priority=np.maximum.reduce([self.prior[a] for a in active if a.bit_count()>1])
                greedy[0]=current
            for x in active:
                if x.bit_count()==1:continue
                rest=tuple(y for y in active if y!=x)
                for groups in self.choices(x):
                    self.stats["actions"]+=1
                    lower=np.full_like(opt[1:],2**30)
                    eligible=self.singles and len(groups)==x.bit_count()
                    if eligible:g_lower=np.full_like(lower,2**30)
                    for selected in groups:
                        stop=x^selected
                        # The reply must contain a real obstacle. Keep all previous restrictions,
                        # including empty subcells and any known failure at a past node.
                        hit=possible&self.hits[selected]
                        for occupied,layout in ((False,hit&~self.hits[stop]),(True,hit&self.hits[stop])):
                            if not layout:continue
                            self.stats["replies"]+=1
                            state=tuple(sorted((*rest,selected,*((stop,) if occupied else ()))))
                            value,greedy_value=self.dp(state,layout)
                            n=len(value)
                            require(n<=len(lower),"failure forest did not shrink")
                            np.minimum(lower[:n],value,out=lower[:n])
                            if n<len(lower):np.minimum(lower[n:],value[-1],out=lower[n:])
                            if eligible:
                                np.minimum(g_lower[:n],greedy_value,out=g_lower[:n])
                                if n<len(lower):np.minimum(g_lower[n:],greedy_value[-1],out=g_lower[n:])
                    require(np.all(lower<2**30),"query without outcome")
                    np.maximum(opt[1:],lower,out=opt[1:])
                    if eligible:
                        match=self.prior[x]==best_priority
                        np.minimum(greedy[1:],g_lower,out=greedy[1:],where=match[None,:])
            if self.singles:require(np.array_equal(opt,greedy),"an optimal greedy tie lost mass")
        self.values[active,possible]=opt,greedy
        return opt,greedy

    def marker(self,active,possible,s,bmax):
        # Brute force whole marked subsets, without ordering weights by value or allocating
        # counts per root. Choose the top e remaining root masses for each such subset.
        h=len(active)
        clean=self.mass[self.full^sum(active)]
        if h==0:return np.broadcast_to(clean,(bmax+1,len(clean)))
        upper=np.full((h+1,len(clean)),2**30,dtype=np.int32)
        upper[0]=0
        for M in bits(possible):
            unmarked=np.sort([self.mass[x&~M] for x in active],axis=0)[::-1]
            np.minimum(upper[1:],unmarked.cumsum(axis=0,dtype=np.int32),out=upper[1:])
        slopes=np.diff(upper,axis=0)
        require(np.all(slopes>=0) and np.all(slopes[1:]<=slopes[:-1]),"nonconcave marker curve")
        return np.array([upper[min(h,max(0,b+h-s))]+clean for b in range(bmax+1)])

    def inspect(self,all_initial=True):
        n=len(self.coords)
        for s in range(n+2):
            hypotheses={}
            for H in range(1<<n):
                if H.bit_count()>s:continue
                active=tuple(root for root in self.roots if H&root)
                hypotheses[active]=hypotheses.get(active,0)|(1<<H)
            for active,possible in hypotheses.items():
                if not all_initial and len(active)!=len(self.roots):continue
                opt,_=self.dp(active,possible)
                full=np.concatenate((opt,np.broadcast_to(opt[-1],(n+2-len(opt),len(opt[0])))))
                upper=self.marker(active,possible,s,n+1)
                require(np.all(full<=upper),"arbitrary-axis upper bound")
                if self.singles:require(np.array_equal(full,upper),"greedy lower mismatch")
                label="one_axis" if self.singles else "weaker"
                self.stats[label+"_conditions"]+=len(opt[0])
                self.stats[label+"_budgets"]+=full.size
                self.stats[label+"_strict_upper"]+=int(np.count_nonzero(full<upper))
                self.stats["hidden_layouts"]+=possible.bit_count()
                if not active:self.stats["initial_all_clean"]+=full.size
                elif len(active)<len(self.roots):self.stats["initial_mixed"]+=full.size
                if s>=n:self.stats["saturating_limits"]+=full.size
                self.stats["zero_mass_checks"]+=int(np.count_nonzero(self.mass[self.full]==0))*len(full)
        self.stats["weight_assignments"]=len(self.weights)
        self.stats["shape_instances"]=1
        self.stats["largest_atoms"]=n
        return self.stats

    def value(self,s,b):
        active=tuple(self.roots)
        possible=sum(1<<H for H in range(self.full+1) if H.bit_count()<=s and all(H&a for a in active))
        actual,_=self.dp(active,possible)
        guessed=self.marker(active,possible,s,b)
        return int(actual[min(b,len(actual)-1),0]),int(guessed[b,0])


def cases():
    for k in range(1,4):
        for sizes in combinations_with_replacement(range(1,7),k):
            if sum(sizes)<=6:yield tuple((n,) for n in sizes),max(2,max(sizes))
    for sizes in ((3,4),(2,2,3)):
        yield tuple((n,) for n in sizes),max(sizes)
    for L in (2,3,4):
        for shapes in (((2,2),),((2,3),),((2,2),(2,)),((3,),(3,)),((2,),(4,)),((5,),)):
            if all(len(row)==1 and row[0]<=L for row in shapes):continue
            yield shapes,L


def run():
    totals=Counter()
    cases_table=[]
    for roots,L in cases():
        affinity()
        n=sum(prod(x) for x in roots)
        weights=list(product((0,1,2),repeat=n))
        graph=Direct(roots,L,weights)
        found=graph.inspect()
        totals.update({k:v for k,v in found.items() if k!="largest_atoms"})
        totals["largest_atoms"]=max(n,totals["largest_atoms"])
        cases_table.append(dict(shapes=roots,L=L,count=found))
        del graph
    reported={}
    for name,roots,L,weights,s,b,want in (
        ("limited_access",((3,),),2,[1]*3,1,1,(1,2)),
        ("two_axes",((2,2),),2,[1]*4,1,1,(2,3)),
        ("root_priority",((2,2),(2,)),2,[2,2,2,2,5,5],2,1,(5,6))):
        graph=Direct(roots,L,[weights])
        observed=graph.value(s,b)
        require(observed==want,"example changed")
        reported[name]=dict(shapes=roots,weights=weights,L=L,s=s,b=b,optimal=observed[0],bound=observed[1])
    return dict(scope="explicit coordinates, all candidate layouts and class replies",
                counts=totals,conditions=cases_table,counterexamples=reported)


if __name__=="__main__":
    result=run()
    store("fixed_game.json",result)
    print(result["counts"])
