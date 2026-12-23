"""Exact rank-word capacity after certifying exchanges of indistinguishable symbols."""
from contextlib import contextmanager
from itertools import product
from collections import Counter
from math import prod,comb
import ctypes as ct
import os,shutil,subprocess,tempfile
from .base import HERE,need,Path,np


def classes(m,edges):
    # y and x can trade places iff every remaining link of x is also a link of y
    # after omitting edges containing both, and conversely.
    stars=[set() for _ in range(m)]
    for edge in edges:
        need(0<edge<(1<<m),"support")
        h=edge
        while h:
            p=h&-h
            stars[p.bit_length()-1].add(edge^p)
            h-=p
    partition=[]
    for a in range(m):
        for group in partition:
            b=group[0]
            if len(stars[a])==len(stars[b]) and all((u&(1<<b)) or u in stars[b] for u in stars[a]):
                group.append(a)
                break
        else:partition.append([a])
    return partition


def encoding(m,edges,parts):
    # Verify the entire orbit by exact cardinality. No trust in class finder.
    masks=[sum(1<<j for j in g) for g in parts]
    need(sorted(v for g in parts for v in g)==list(range(m)) and all(parts),"partition")
    need(len(edges)==len(set(edges)),"repeated support")
    counts=Counter(tuple((h&u).bit_count() for u in masks) for h in edges)
    words=[]
    sizes=[len(g) for g in parts]
    for terms,k in sorted(counts.items()):
        need(k==prod(comb(L,t) for L,t in zip(sizes,terms,strict=True)),"incomplete type class")
        index=0
        for s,a in reversed(list(zip(sizes,terms,strict=True))):index=index*(s+1)+a
        words.append((index,sum(1<<i for i,d in enumerate(terms) if d)))
    return words


def canonical(m,n,edges,parts):
    """Independent check on larger alphabets by trying every last label on canonical prefixes.

    No numerical profile flags, cumulative OR, or flattened indices. The reader
    can permute the labels of each class by the orbit verification.
    """
    cuts=m
    d={}
    for state in product(*(range(len(g)+1) for g in parts)):
        rank=sum(state)
        if not rank:
            d[state]=[(0,0)]+[(-1,-1)]*(cuts-1)
            continue
        present=sum(1<<v for g,a in zip(parts,state,strict=True) for v in g[:a])
        bad=0
        for edge in edges:
            if edge&present==edge:bad|=edge
        weight=rank**n-(rank-1)**n
        table=[[-1,-1] for _ in range(cuts)]
        for i,t in enumerate(state):
            if not t:continue
            eligible=not bad&(1<<parts[i][t-1])
            prev=d[state[:i]+(t-1,)+state[i+1:]]
            for b,(no,yes) in enumerate(prev[:max(1,rank-1)]):
                if no>=0:
                    table[b][0]=max(table[b][0],no)
                    if eligible and rank>1:table[b+1][1]=max(table[b+1][1],no+weight)
                if yes>=0:
                    if rank>1:table[b+1][0]=max(table[b+1][0],yes)
                    if eligible:table[b][1]=max(table[b][1],yes+weight)
        d[state]=table
    answer=[]
    for x,y in d[tuple(len(g) for g in parts)]:
        answer.append(max(x,y,answer[-1] if answer else 0))
    return answer


@contextmanager
def engine():
    win=os.name=="nt"
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/("quotient.dll" if win else "quotient.so")
        subprocess.run([shutil.which("g++"),"-std=c++17","-O3","-Wall","-Wextra","-shared",
          "-static" if win else "-fPIC",str(HERE/"quotient.cpp"),"-o",str(path)],check=True)
        lib=ct.CDLL(str(path))
        i=ct.c_int
        a=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags="C_CONTIGUOUS")
        u=np.ctypeslib.ndpointer(dtype=np.uint64,ndim=1,flags="C_CONTIGUOUS")
        lib.quotient.argtypes=[i,i,i,a,i,a,u,a,a]
        lib.labelled.argtypes=[i,i,i,u,a]
        lib.quotient.restype=lib.labelled.restype=i
        def solve(m,n,edges,plans=None):
            need(0<m<=63 and 1<=n<=4 and all(0<z.bit_count()<=n for z in edges),"short root")
            part=classes(m,edges)
            sizes=list(map(len,part))
            pairs=encoding(m,edges,part)
            data=np.zeros(m,np.int32)
            selected=np.full(m*m,-1,np.int32)
            states=prod(t+1 for t in sizes)
            need(states<=200000,("large quotient",m,n,sizes))
            status=lib.quotient(m,n,len(part),np.asarray(sizes,np.int32),len(pairs),
                   np.array([a for a,b in pairs],np.int32),np.array([b for a,b in pairs],np.uint64),data,selected)
            need(not status,("capacity",status))
            values=data.tolist()
            if plans is not None:
                for budget,row in enumerate(selected.reshape((m,m)).tolist()):
                    avail=[list(g) for g in part]
                    order=[avail[i//2].pop() for i in row]
                    flags=[i%2 for i in row]
                    need(min(row)>=0 and sorted(order)==list(range(m)),"witness permutation")
                    need(sum(u!=v for u,v in zip(flags,flags[1:]))<=budget,"witness price")
                    need(sum((j**n-(j-1)**n)*v for j,v in enumerate(flags,1))==values[budget],"witness mass")
                    remaining=(1<<m)-1
                    for a,take in zip(reversed(order),reversed(flags),strict=True):
                        if take:
                            need(not any(z&(1<<a) and z&remaining==z for z in edges),"witness obstacle")
                        remaining^=1<<a
                    plans.append([order,flags])
            if m<=17:
                tmp=np.zeros(m,np.int32)
                need(lib.labelled(m,n,len(edges),np.array(sorted(edges),np.uint64),tmp)==0,"labelled")
                other=tmp.tolist()
            else:other=canonical(m,n,edges,part)
            need(values==other and values==sorted(values) and 0<=values[-1]<=m**n,"solver mismatch")
            need(values[0]==(0 if edges else m**n),"budget zero")
            return values,states,part
        try:yield solve
        finally:
            if win:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
