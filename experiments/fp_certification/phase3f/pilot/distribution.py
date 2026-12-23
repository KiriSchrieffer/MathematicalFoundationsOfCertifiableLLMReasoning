"""Every one-cut set for three weighted examples, direct enumeration in quarter units."""
from .base import OUT,archive,wire,need
import sys


def score(m,s,step):
    costs=[[4]*m for _ in range(m)]
    for i in range(s):costs[i][4*s]-=step
    costs[s][0]+=s*step
    bad=[(i,s+i) for i in range(s)]
    need(sum(map(sum,costs))==4*m*m and min(map(min,costs))>0 and
         sum(costs[a][b] for a,b in bad)==4*s,"probabilities")
    A=B=0
    for word in range(1<<m):
        selected=[(word>>i)&1 for i in range(m)]
        if not any(selected[i] and selected[j] for i,j in bad):
            A=max(A,sum(costs[i][j] for i in range(m) if selected[i] for j in range(m) if selected[j]))
        if not any(selected[i] or selected[j] for i,j in bad):
            A=max(A,sum(costs[i][j] for i in range(m) for j in range(m) if selected[i] or selected[j]))
        if not any(selected[i] for i,_ in bad):
            B=max(B,sum(sum(costs[i]) for i in range(m) if selected[i]))
        if not any(selected[j] for _,j in bad):
            B=max(B,sum(costs[i][j] for i in range(m) for j in range(m) if selected[j]))
    need((A>B)==(step<2) and (A==B)==(step==2),"one-cut comparison")
    if step==2:need(A==4*(m*m-4*s*s)-2*s,"critical mass")
    return dict(denominator=4*m*m,tv_numerator=step*s,rank=A,axis=B)


def run(save):
    cases={str(4*s+1):[score(4*s+1,s,step) for step in range(4)] for s in (1,2,3)}
    archive(OUT/"distribution.json",wire(cases),save)
    print(cases["9"])


if __name__=="__main__":run("--save" in sys.argv)
