"""Compare prospective sample sizes with the same finite-panel test, without drawing seeds."""
from fractions import Fraction
import sys
from .design import population_tail as tail
from .base import OUT,wire,archive,need


def candidates():
    M=4096
    null=3686
    rows=[]
    for n in (96,128,160,192,256,288,320,352,384,448,512):
        k=next(x for x in range((n*9)//10,n+1) if tail(M,n,null,x)<=Fraction(1,20))
        alpha=tail(M,n,null,k)
        prev=tail(M,n,null,k-1)
        need(alpha<=Fraction(1,20)<prev,"threshold")
        rows.append(dict(sample=n,at_least=k,size=float(alpha),previous=float(prev),power_3840=float(tail(M,n,3840,k)),
              power_3892=float(tail(M,n,3892,k)),pairs=(64**5)*n,scan_h_estimate=127.509137*n/3600))
    choice=next(r for r in rows if r["power_3840"]>=.8)
    return dict(panel=M,null=null,reviewed=rows,selected=choice)


if __name__=="__main__":
    results=candidates()
    archive(OUT/"power.json",wire(results),"--save" in sys.argv)
    print(results["selected"])
