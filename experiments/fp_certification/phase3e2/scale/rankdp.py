"""C3. Budgets paid per cut between consecutive ranks, prior ordering charged separately."""
from ..pipeline import require


def curve(p,w,budget=None):
    """For each cap return (count, selected rank mask, actual fee)."""
    m=len(w)
    require(list(p)==sorted(set(p)) and all(type(x) is int and 1<=x<=m for x in p),"positions")
    require(m>0 and all(type(x) is int and x>=0 for x in w),"nonnegative rank rewards")
    if budget is None:budget=m-1
    require(type(budget) is int and budget>=0,"cuts")
    # (number of chosen ranks to the right, previous bit, price) -> best (value,mask)
    state={(0,2,0):(0,0)}
    for r in range(m,0,-1):
        dest={}
        for (cnt,after,spent),(amount,mask) in state.items():
            for bit in (0,1):
                if bit and (cnt>=len(p) or r>p[-1-cnt]):continue
                cost=spent+int(after!=2 and after!=bit)
                if cost>budget:continue
                key=(cnt+bit,bit,cost)
                val=amount+bit*w[r-1],mask+(bit<<(r-1))
                if key not in dest or val>dest[key]:dest[key]=val
        state=dest
    best=[(0,0,0)]*(budget+1)
    for (_,_,spent),val in state.items():
        best[spent]=max(best[spent],(*val,spent))
    for i in range(1,len(best)):
        if best[i][0]<=best[i-1][0]:best[i]=best[i-1]
    return best


def lift(order,passing,mask):
    """Construct the new order from a checked vector of passing ranks."""
    m=len(order)
    require(sorted(order)==list(range(m)) and type(mask) is int and 0<=mask<1<<m,"order or mask")
    p=sorted(set(passing))
    require(len(p)==len(passing) and all(1<=r<=m for r in p),"invalid positions")
    slots=[r for r in range(1,m+1) if mask>>(r-1)&1]
    take=len(slots)
    require(take<=len(p),"too many accepted")
    selected=p[len(p)-take:]
    require(all(r<=s for r,s in zip(slots,selected,strict=True)),"infeasible deadline")
    picked={r:order[s-1] for r,s in zip(slots,selected,strict=True)}
    other=iter(token for i,token in enumerate(order,1) if i not in set(selected))
    return [picked[i] if i in picked else next(other) for i in range(1,m+1)]


def ranges(mask,m):
    if not (0<=mask<1<<m and m>=1):raise ValueError("word")
    start=1
    for i in range(1,m):
        if ((mask>>i)^(mask>>(i-1)))&1:
            yield start,i,(mask>>(i-1))&1
            start=i+1
    yield start,m,(mask>>(m-1))&1
