"""Groupwise half-ULP bounds for graph F. No F0 calls or per-sequence enumeration.

Input/output endpoints are binary32 numbers expressed in units I^-1.
The absolute local errors of all rounded operations use I^-2 units. All
decisions stay in integer arithmetic. Only the target and unresolved rivals
need the last-layer prefix analysis.
"""
from math import prod

from ..phase3c import arithmetic as fp
from ..phase3c.checker import validate, require, dot

I = fp.ONE
J = I*I
Z = J*J
U = 1 << 24
BITS = 40


def half(magnitude):
    """Half spacing at an upper magnitude, both in units of 2^-298."""
    if not 0 <= magnitude <= fp.MAX*I:
        raise ArithmeticError("range proof insufficient")
    return 0 if not magnitude else 1 << max(148, magnitude.bit_length()-25)


def endpoints(x, y, add=False):
    """Monotone RN enclosure and local error. x,y are pre-RN in I^-2 units."""
    a,b = min(x,y),max(x,y)
    lo,hi = fp.rn(a,I),fp.rn(b,I)
    bound = max(-a,b)
    limit = half(bound)
    if add and bound <= (1<<23)*I:
        limit = 0  # the exact sum of two binary32 numbers is on the subnormal grid
    if lo == hi:
        limit = min(limit,max(hi*I-a,b-lo*I))
    return lo,hi,limit


def add_range(x, y, a, b):
    return endpoints((x+a)*I,(y+b)*I,True)


def product_loss(h, value, dmin, dmax):
    """Conditional bound on | RN(RN(h/D) v) - (h/D) v |, plus its range."""
    pmin,pmax = fp.rn(h*I,dmax),fp.rn(h*I,dmin)
    lo,hi,r = endpoints(pmin*value,pmax*value)
    div = half(-((-h*J)//dmin))
    l1 = -((-div*abs(value))//I) + r
    # Distance between two intervals; particularly sharp for a constant D.
    # h*value/D is in I^-1 units. Round the endpoints OUT in I^-2 units.
    v = h*value*I
    cl = v//(dmax if v>=0 else dmin)
    ch = -((-v)//(dmin if v>=0 else dmax))
    l2 = max(hi*I-cl,ch-lo*I)
    return lo,hi,min(l1,l2)


def projected_ranges(source, column):
    """Intervals for actual rounded partial sums; loss excludes input variation."""
    low=high=loss=0
    for index,((a,b),weight) in enumerate(zip(source,column,strict=True)):
        x,y,p = endpoints(a*weight,b*weight)
        loss += p
        if index:
            low,high,r = add_range(low,high,x,y)
            loss += r
        else:
            low,high = x,y
    return low,high,loss


def output_loss(source, column):
    """Half-ULP readout without evaluating the final output of any sequence."""
    left=right=loss=0
    for index,((a,b),weight) in enumerate(zip(source,column,strict=True)):
        x,y=a*weight,b*weight
        left += min(x,y)
        right += max(x,y)
        loss += half(max(abs(x),abs(y)))
        if index:
            loss += half(max(-left,right)+loss)
    return loss


def prepare(w):
    validate(w)
    return fp.front(w)


class Bound:
    def __init__(self,w):
        self.r,self.s,self.v=prepare(w)
        self.O=list(zip(*w["O"],strict=True))
        self.U=list(zip(*w["U"],strict=True))
        self.matrix=w["O"]
        self.k=len(w["P"])
        self.scale=U**(self.k-1)
        self.ends=[]
        for i in range(1,self.k+1):
            d=self.k-max(i,2)+1
            self.ends.append(((U-1)**d*U**(self.k-1-d),(U+1)**d*U**(self.k-1-d)))

    def envelope(self,axes):
        require(len(axes)==self.k and len(axes[-1])==1,"fixed query required")
        for axis in axes:
            require(bool(axis) and len(axis)==len(set(axis))
                    and all(type(t) is int and 0<=t<len(self.U) for t in axis),"invalid option")
        q=axes[-1][0]
        m=max(map(max,axes))
        require(max(map(min,axes))==m,"group has no common target")
        scores=[[row[t] for t in a] for row,a in zip(self.s[q],axes,strict=True)]
        M=max(map(max,scores))
        require(max(map(min,scores))==M,"group has no fixed maximum score")
        h=[[fp.exp_neg(fp.rn(s-M)) for s in row] for row in scores]
        dmin=dmax=0
        for row in h:
            dmin=fp.rn(dmin+min(row))
            dmax=fp.rn(dmax+max(row))
        require(I<=dmin<=dmax<=self.k*I,"denominator range")
        dim=len(self.O)
        z=[(0,0)]*dim
        rz=[0]*dim
        terms=[]
        for i,axis in enumerate(axes):
            layer=[]
            for t,weight in zip(axis,h[i],strict=True):
                layer.append([product_loss(weight,v,dmin,dmax) for v in self.v[i][t]])
            terms.append([[entry[2] for entry in xs] for xs in layer])
            for a in range(dim):
                low=min(xs[a][0] for xs in layer)
                high=max(xs[a][1] for xs in layer)
                if i:
                    low,high,err=add_range(*z[a],low,high)
                    rz[a]+=err
                z[a]=(low,high)
        y=[]
        ry=[]
        for skip,col in zip(self.r[q],self.O,strict=True):
            low,high,err=projected_ranges(z,col)
            low,high,add=add_range(low,high,skip,skip)
            y.append((low,high))
            ry.append(err+add)
        return dict(q=q,m=m,M=M,h=h,dmin=dmin,dmax=dmax,z=z,rz=rz,terms=terms,y=y,ry=ry)

    def prove(self,axes,rivals=None):
        info=self.envelope(axes)
        q,m=info["q"],info["m"]
        dmin,dmax=info["dmin"],info["dmax"]
        r=self.r[q]
        tm=output_loss(info["y"],self.U[m])
        if rivals is None:
            rivals=[j for j in range(len(self.U)) if j!=m]
        require(bool(rivals) and len(set(rivals))==len(rivals) and
                all(type(j) is int and j!=m and 0<=j<len(self.U) for j in rivals),"rival selection")
        results=[]
        for j in rivals:
            delta=[a-b for a,b in zip(self.U[m],self.U[j],strict=True)]
            direction=[dot(row,delta) for row in self.matrix]
            proj=list(map(abs,direction))
            # Signals and errors below use scale I^4, weighted sums I^5.
            a=dot(r,delta)*J
            e_z=dot(info["rz"],proj)
            e_o=dot(info["ry"],list(map(abs,delta)))*I
            e_u=(tm+output_loss(info["y"],self.U[j]))*J
            fixed=e_z+e_o+e_u
            layers=[]
            for i,opts in enumerate(axes):
                layers.append([(h,dot(self.v[i][t],direction)*I,dot(p,proj))
                    for t,h,p in zip(opts,info["h"][i],info["terms"][i],strict=True)])

            const=fixed+sum(max(p for h,b,p in row) for row in layers)
            separate=local=0
            for (l,u),row in zip(self.ends,layers,strict=True):
                coef=(a-const)*(l if a>=const else u)
                alpha=(a-fixed)*(l if a>=fixed else u)
                separate+=min(h*(b*self.scale+coef) for h,b,p in row)
                local+=min(h*(b*self.scale+alpha)-dmax*p*self.scale for h,b,p in row)
            # Interval-on-D alternative. No claim of simultaneous attainability.
            exact_range=((dmin if a>=const else dmax)*(a-const)+
                         sum(min(h*b for h,b,p in row) for row in layers))*self.scale
            best=max(separate,local,exact_range)
            # A shared, unweighted logit lower endpoint for reporting and testing.
            denom=(dmax if best>=0 else dmin)*self.scale*Z
            results.append(dict(rival=j, uniform=(separate<<BITS)//(I*self.scale*Z),
                                coupled=(local<<BITS)//(I*self.scale*Z),
                                ranged=(exact_range<<BITS)//(I*self.scale*Z),
                                lower=(best<<BITS)//denom,
                                weighted=(best<<BITS)//(I*self.scale*Z)))
        return results
