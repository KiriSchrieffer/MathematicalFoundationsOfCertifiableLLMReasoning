"""Mixed root sizes, nonnegative masses on one scale and arbitrary budgets."""
from heapq import heappop,heappush
from ..pipeline import require


def residuals(cells):
    require(all(row and all(type(v) is int and v>=0 for v in row) for row in cells),"weight")
    answer=[]
    for row in cells:
        left=sum(row)
        values=[]
        for z in sorted(row,reverse=True):
            left-=z
            values.append(left)
        answer.append(values)
    return answer


def curve(cells,s):
    """All e from 0 to h. Cost is computed with at most s obstruction marks."""
    h=len(cells)
    require(type(s) is int and s>=h,"impossible")
    table=residuals(cells)
    out=[None]*(h+1)
    for t in sorted({0}|{x for row in table for x in row}):
        cost=sum(max(0,r[0]-t) for r in table)
        candidates=[]
        for i,row in enumerate(table):
            for k,(a,b) in enumerate(zip(row,row[1:])):
                delta=max(a-t,0)-max(b-t,0)
                if not delta:break
                candidates.append((-delta,k,i))
        candidates.sort()
        picks=[1]*h
        for z,k,i in candidates[:s-h]:
            require(picks[i]==1+k,"marginal order")
            cost+=z
            picks[i]+=1
        alloc=tuple(picks)
        for e in range(h+1):
            score=e*t+cost
            if out[e] is None or score<out[e][0]:out[e]=(score,t,alloc)
    return out


def bound(cells,s,b):
    require(type(b) is int and b>=0,"budget")
    return curve(cells,s)[min(len(cells),max(0,b+len(cells)-s))]


def replay(cells,s,b,value,t,alloc):
    """Use all breakpoints, without trusting the supplied allocation or sort."""
    h=len(cells)
    require(type(value) is type(t) is int and t>=0 and len(alloc)==h and s>=h and b>=0 and
            all(type(a) is int and 1<=a<=len(r) for a,r in zip(alloc,cells,strict=True)) and sum(alloc)<=s,"format")
    e=min(h,max(0,b+h-s))
    witness=sorted((sum(sorted(row)[:len(row)-a]) for a,row in zip(alloc,cells,strict=True)),reverse=True)
    require(sum(witness[:e])==value==t*e+sum(max(0,x-t) for x in witness),"upper")
    table=[]
    for row in cells:
        x=[0]
        for u in sorted(row)[:-1]:x.append(x[-1]+u)
        table.append(x[::-1])
    for y in {0}|{x for r in table for x in r}:
        increments=[]
        cost=e*y
        for row in table:
            price=[max(a,y) for a in row]
            cost+=price[0]-y
            increments.extend(x-z for x,z in zip(price,price[1:]))
        require(cost-sum(sorted(increments,reverse=True)[:s-h])>=value,"lower")
    return True


def anytime(cells,choose):
    """Each listed root starts occupied. No count or stopping argument."""
    residuals(cells)
    active=[]
    pieces=[]
    for i,row in enumerate(cells):
        items=sorted((-w,k) for k,w in enumerate(row))
        alive=set(range(len(row)))
        total=sum(row)
        pieces.append([total,items,alive])
        if len(row)>1:heappush(active,(-total-items[0][0],i))
    gain=0
    yield gain
    while active:
        neg,i=heappop(active)
        total,items,alive=pieces[i]
        require(-neg==total+items[0][0],"priority")
        # Explicit labels are billed separately from maintaining the priority queue.
        t,dirty=choose(i,tuple(sorted(alive)))
        require(type(t) is int and t in alive and type(dirty) is bool,"feedback")
        alive.remove(t)
        total-=cells[i][t]
        if not dirty:gain+=total
        elif len(alive)>1:
            while items[0][1] not in alive:heappop(items)
            pieces[i][0]=total
            heappush(active,(-total-items[0][0],i))
        yield gain
