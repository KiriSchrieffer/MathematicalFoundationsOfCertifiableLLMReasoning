"""Independent fixed-addition suffix oracle using monotone binary searches.

This code never calls the production upper()/period() or the grid DP. All
contiguous cuts and plateau ends are obtained by binary search on AP indices.
"""
from .runtime import ref,I,MAX,need
from functools import lru_cache


def invert(P):
    return -P[1],-P[0],P[2]


def profile(v,seq):
    route=[]
    values=[]
    for t in seq:
        z=v+t
        g=max(0,abs(z).bit_length()-24)
        route.append(-g if z<0 else g)
        v=ref.rn(z)
        values.append(v)
    return tuple(route),tuple(values)


def last_ok(l,h,valid):
    need(valid(l),"empty monotone slice")
    while l<h:
        t=(l+h+1)//2
        if valid(t):
            l=t
        else:
            h=t-1
    return l


def minimum(A,B,threshold,left,right):
    for a in (A,B):
        l,h,s=a
        need(-MAX<=l<=h<=MAX and (h-l)%s==0 and s>0 and not s&(s-1),"malformed AP")
    need(A[1]-B[0]>=threshold and left and right,"unsupported reduction")
    if A[2]<B[2]:
        z,x,y,p=minimum(invert(B),invert(A),threshold,
                         [-a for a in right],[-a for a in left])
        return z,-y,-x,p
    for x in A[:2]:profile(x,left)
    for y in B[:2]:profile(y,right)
    p=A[2]
    count=(A[1]-A[0])//p+1
    begin=max(0,(B[0]+threshold-A[0]+p-1)//p)
    cap=max(0,(B[1]+threshold-A[0]+p-1)//p)

    @lru_cache(maxsize=2048)
    def record(i):
        nonlocal visits
        x=A[0]+i*p
        index=min((B[1]-B[0])//B[2],(x-threshold-B[0])//B[2])
        y=B[0]+index*B[2]
        need(index>=0 and begin<=i<count and x-y>=threshold,"bad partner")
        a,u=profile(x,left)
        b,v=profile(y,right)
        visits+=1
        return a+b,u+v,(u[-1]-v[-1],x,y)
    visits=0
    selected=[]
    if cap<count:selected.append(record(cap)[-1])
    blocks=[]
    while begin<min(cap,count):
        signature=record(begin)[0]
        end=last_ok(begin,min(cap,count)-1,lambda k:record(k)[0]==signature)
        j=max(range(len(signature)),key=lambda i:abs(signature[i]))
        modulus=2<<abs(signature[j])
        stop=min(end,begin+max(1,modulus//p)-1)
        inside=begin
        plateaus=[]
        while inside<=stop:
            v=record(inside)[1][j]
            finish=last_ok(inside,stop,lambda k:record(k)[1][j]==v)
            selected.append(record(finish if j<len(left) else inside)[-1])
            plateaus.append((inside,finish,v))
            inside=finish+1
        need(1<=len(plateaus)<=3,"coarse prefix count")
        blocks.append(dict(first=begin,last=end,period=modulus,steps=plateaus))
        begin=end+1
    best=min(selected)
    return *best,dict(calls=visits,regions=blocks)
