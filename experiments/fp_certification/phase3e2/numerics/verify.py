"""Independent proof checker. Does not import any candidate or optimizer module.

The trusted numerical primitives are the frozen scalar binary32 code and
the shape validator. Rebuild by sign-selecting independent box endpoints.
Replay a *single* suffix cut. Verify rational dual optimality by zero in the
interval of active slopes, without constructing lower envelopes.
"""
from fractions import Fraction as F
from math import gcd
from ...phase3c import arithmetic as fp
from ...phase3c.checker import validate,require

I=fp.ONE
J=I**2
Z=I**4
Q=1<<40


def _H(m):
    require(0<=m<=fp.MAX*I,"range")
    return max(1<<148, (1 << max(0,m.bit_length()-1)) >> 24) if m else 0


def _minstep(x,y):
    m=0 if x<=0<=y else min(abs(x),abs(y))
    return 1 << max(0,m.bit_length()-24)


def add_error(x,y,v,w):
    """Independently intersect a signed lattice with the rounding cells."""
    a,b=x+v,y+w
    if a==b:
        r=(fp.rn(a)-a)*I
        return r,r
    size=max(abs(a),abs(b))
    if size<=1<<23:
        return 0,0
    grid=1<<max(0,size.bit_length()-24)
    if grid!=_minstep(a,b):
        radius=_H(size*I)
        return -radius,radius
    if grid==1:
        return 0,0
    strides=[_minstep(s,t) for s,t in ((x,y),(v,w)) if s!=t]
    stride=min(strides)
    limit=min(b,a+max(0,2*grid-stride))
    residual=[]
    for q in range(a//grid-1,limit//grid+2):
        left=max(a,q*grid-grid//2+(q%2))
        right=min(limit,q*grid+grid//2-(q%2))
        l=a+((left-a+stride-1)//stride)*stride
        u=a+((right-a)//stride)*stride
        if l<=u:
            residual.extend(((q*grid-u)*I,(q*grid-l)*I))
    require(residual,"lattice has no point")
    return min(residual),max(residual)


def _multiply(a,b,w):
    lo,hi=sorted((a*w,b*w))
    p,q=fp.rn(lo,I),fp.rn(hi,I)
    if p==q:
        residual=(p*I-hi,p*I-lo)
    else:
        spacing=_minstep(a,b)
        if (b-a)//spacing<=12 and (b-a)%spacing==0:
            terms=[fp.rn(x*w,I)*I-x*w for x in range(a,b+1,spacing)]
            residual=(min(terms),max(terms))
        else:
            bound=_H(max(abs(lo),abs(hi)))
            residual=(-bound,bound)
    return (p,q),residual


def _center(h,dl,dh,t):
    # Direct rational form, conditional on the selected token.
    p0,p1=fp.rn(h*I,dh),fp.rn(h*I,dl)
    (a,b),(left,right)=_multiply(p0,p1,t)
    bound=_H((h*J+dl-1)//dl)
    radius=(abs(t)*bound+I-1)//I
    raw=h*t*I
    l=min(raw//dl,raw//dh)
    u=max((raw+dl-1)//dl,(raw+dh-1)//dh)
    # On conditional D the unsigned parent envelope is redundant: both
    # contributing radii shrink and the product interval itself is nested.
    r,s=max(left-radius,a*I-u),min(right+radius,b*I-l)
    require(r<=s,"conditional product")
    return (a,b),(r,s)


def _image(src,col):
    """The extreme dot products on a coordinate box use the same signs at each prefix."""
    mins=[x if a>=0 else y for (x,y),a in zip(src,col,strict=True)]
    maxs=[y if a>=0 else x for (x,y),a in zip(src,col,strict=True)]
    return fp.dot(mins,col),fp.dot(maxs,col)


def _steps(src,col):
    """List (exact product limits, rounded limits, prior accumulator, sum radius)."""
    rows=[]
    pl=pu=left=right=err=0
    for i,((a,b),weight) in enumerate(zip(src,col,strict=True)):
        x,y=sorted((weight*a,weight*b))
        mr=_H(max(abs(x),abs(y)))
        left+=x
        right+=y
        err+=mr
        if i:
            err+=_H(max(abs(left),abs(right))+err)
        p,q=(fp.rn(x,I)*I,fp.rn(y,I)*I) if len(src)>1 else (x-mr,y+mr)
        e=_H(max(abs(pl+p),abs(pu+q))) if i else 0
        if max(abs(pl+p),abs(pu+q))<=(1<<23)*I:
            e=0
        rows.append((mr,p,q,pl,pu,e))
        if i+1<len(src):
            pl,pu=fp.rn(pl+p,I)*I,fp.rn(pu+q,I)*I
    return rows,err


def _suffix(src,col1,col2,stage1,stage2,start,grid):
    require(type(start) is int and 0<=start<len(src),"cut index")
    first,_=stage1
    second,_=stage2
    gap=first[start][3]-second[start][4]
    for i in range(start,len(src)):
        ra,l1,_,_,_,e1=first[i]
        rb,_,h2,_,_,e2=second[i]
        slope=col1[i]-col2[i]
        gap+=max(l1-h2,min(x*slope for x in src[i])-ra-rb)-e1-e2
        if grid:
            unit=I
            if i+1<len(src):
                unit*=min(_minstep(seq[i+1][3]//I,seq[i+1][4]//I)
                          for seq in (first,second))
            gap=(gap+unit-1)//unit*unit
    return gap


def _linear_error(src,col,*,out=False):
    a=b=u=v=0
    for i,((x,y),w) in enumerate(zip(src,col,strict=True)):
        if out and len(src)==1:
            h=_H(max(abs(x*w),abs(y*w)))
            return -h,h
        (p,q),(l,r)=_multiply(x,y,w)
        u+=l
        v+=r
        if i:
            if out and i+1==len(src):
                rr=_H(max(abs(a+p),abs(b+q))*I)
                return u-rr,v+rr
            l,r=add_error(a,b,p,q)
            u+=l
            v+=r
        a,b=fp.rn(a+p),fp.rn(b+q)
    return u,v


def _project_error(src,col,skip):
    a,b=_image(src,col)
    x,y=_linear_error(src,col)
    l,r=add_error(skip,skip,a,b)
    return x+l,y+r


def _minproj(intervals,weights):
    return sum(min(w*x,w*y) for (x,y),w in zip(intervals,weights,strict=True))


def _dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def _den(ht):
    a=b=0
    for choices in ht:
        a=fp.rn(a+min(choices))
        b=fp.rn(b+max(choices))
    return a,b


def _z(values,tokens,ht,conditional):
    """Aligned projection table. Recompute denominator extrema from scratch."""
    d=len(values[0][0])
    z=[(0,0)]*d
    errors=[]
    limits=_den(ht)
    for i,axis in enumerate(tokens):
        row=[]
        lls=[[] for _ in z]
        uls=[[] for _ in z]
        for t,h in zip(axis,ht[i],strict=True):
            if conditional:
                one=ht.copy()
                one[i]=[h]
                dl,dh=_den(one)
            else:
                dl,dh=limits
            term=[]
            for a,value in enumerate(values[i][t]):
                (p,q),(u,v)=_center(h,dl,dh,value)
                x,y=z[a]
                lls[a].append(fp.rn(x+p))
                uls[a].append(fp.rn(y+q))
                l,r=add_error(x,y,p,q) if i else (0,0)
                term.append((u+l,v+r))
            row.append(term)
        z=[(min(l),max(r)) for l,r in zip(lls,uls,strict=True)]
        errors.append(row)
    return z,errors


def _dual(terms,alpha,dl,dh,mult):
    require(type(mult) is list and len(mult)==2 and all(type(x) is int for x in mult)
            and mult[1]>0 and gcd(*mult)==1,"multiplier encoding")
    # z_i is scaled by 2^-149, corrections by 2^-596. Direct evaluation
    # at a supplied rational multiplier suffices to check the lower bound.
    n,d=mult
    k=len(terms)
    unit=1<<24
    scale=unit**(k-1)
    upper=lower=None
    value=None
    for D in set((dl,dh)):
        for r in (unit-1,unit+1):
            cost=D*(alpha*d-n)*scale
            l=h=-D*scale
            for index,options in enumerate(terms):
                p=k-max(1,index)
                weight=r**p*unit**(k-1-p)
                lines=[((x*b+D*c)*d*scale+n*weight*x,x*weight) for x,b,c in options]
                y=min(lines)[0]
                active=[s for a,s in lines if a==y]
                cost+=y
                l+=min(active)
                h+=max(active)
            if value is None or cost<value:
                value=cost
                lower,upper=l,h
            elif cost==value:
                lower,upper=min(l,lower),max(h,upper)
    # A concave PL function has its global maximum iff active slopes
    # straddle zero, including constant rays, k=1 and a zero multiplier.
    require(lower<=0<=upper,"dual witness not optimal")
    return F(value,d*scale)


def _check_keys(record,expected):
    require(type(record) is dict and set(record)==set(expected),"invalid fields")
    for key,val in expected.items():
        if type(val) is dict:
            _check_keys(record[key],val)
        else:
            require(type(record[key]) is type(val) and record[key]==val,"wrong "+key)


class Checker:
    """Replay the supplied directions. Weights, axes and rival list are trust inputs.

    This is a verifier of a cell, not a global coverage counter. The caller
    must verify every rival omitted here via a separate, valid argument.
    """
    def __init__(self,w,*,bound=None):
        validate(w)
        self.r,self.s,self.v=fp.front(w)
        self.O=list(zip(*w["O"],strict=True))
        self.U=list(zip(*w["U"],strict=True))
        if bound is not None:
            require((bound.r,bound.s,bound.v,bound.O,bound.U)==
                    (self.r,self.s,self.v,self.O,self.U),"stale front end")

    def verify(self,axes,rivals,claims):
        require(type(axes) in (list,tuple) and len(axes)==len(self.v)
            and all(type(a) in (list,tuple) and a and all(type(t) is int and 0<=t<len(self.U)
                    for t in a) and len(a)==len(set(a)) for a in axes)
            and len(axes[-1])==1,"invalid cell")
        q=axes[-1][0]
        m=max(max(a) for a in axes)
        require(any(all(t==m for t in a) for a in axes),"varying label")
        if rivals is None:
            rivals=[j for j in range(len(self.U)) if j!=m]
        require(type(rivals) in (list,tuple) and rivals and
                all(type(j) is int and 0<=j<len(self.U) and j!=m for j in rivals)
                and len(set(rivals))==len(rivals),"bad rival list")
        require(type(claims) is list and len(claims)==len(rivals),"coverage mismatch")
        scores=[[self.s[q][i][t] for t in a] for i,a in enumerate(axes)]
        M=max(map(max,scores))
        require(any(all(x==M for x in a) for a in scores),"varying maximum")
        ht=[[fp.exp_neg(fp.rn(x-M)) for x in a] for a in scores]
        dl,dh=_den(ht)
        z,_=_z(self.v,axes,ht,False)
        Y=[]
        for col,r in zip(self.O,self.r[q],strict=True):
            l,u=_image(z,col)
            Y.append((fp.rn(l+r),fp.rn(u+r)))
        context=None
        tm=_steps(Y,self.U[m])
        for j,rec in zip(rivals,claims,strict=True):
            require(type(rec) is dict and all(k in rec for k in ("prefix_cut","lattice_cut")),
                    "missing prefix witness")
            col1,col2=self.U[m],self.U[j]
            delta=[a-b for a,b in zip(col1,col2,strict=True)]
            tj=_steps(Y,col2)
            p0,p1=rec["prefix_cut"],rec["lattice_cut"]
            a=_minproj(Y,delta)-tm[1]-tj[1]
            b=_suffix(Y,col1,col2,tm,tj,p0,False)
            c=_suffix(Y,col1,col2,tm,tj,p1,True)
            best=max(a,b,c)
            unweighted=best*Q//J
            weighted=best*(dl if best>=0 else dh)*Q//(I*J)
            expected=dict(rival=j,box=a*Q//J,prefix=b*Q//J,lattice=c*Q//J,
                          prefix_cut=p0,lattice_cut=p1)
            for name in ("dual","focus"):
                if name not in rec:
                    continue
                packet=rec[name]
                require(type(packet) is dict and "multiplier" in packet,"dual witness")
                if context is None:
                    zs,errs=_z(self.v,axes,ht,True)
                    ys=[]
                    sy=[]
                    for col,r in zip(self.O,self.r[q],strict=True):
                        l,u=_image(zs,col)
                        ys.append((fp.rn(l+r),fp.rn(u+r)))
                        sy.append(_project_error(zs,col,r))
                    context=(errs,ys,sy)
                errs,ys,sy=context
                out=_linear_error(ys,col1,out=True)[0]-_linear_error(ys,col2,out=True)[1]
                alpha=(_dot(self.r[q],delta)+out)*J+_minproj(sy,delta)*I
                direction=[_dot(row,delta) for row in zip(*self.O,strict=True)]
                witness={"multiplier":packet["multiplier"]}
                anchor=None
                if name=="focus":
                    anchor=packet.get("anchor")
                    columns=packet.get("columns")
                    require(type(anchor) is int and 0<=anchor<len(axes) and len(axes[anchor])>1,
                            "invalid anchor")
                    require(type(columns) is list and all(type(v) is int and 0<=v<len(self.O) for v in columns)
                            and len(set(columns))==len(columns)<len(self.O),"bad projection subset")
                    witness.update(anchor=anchor,columns=columns)
                terms=[]
                for i,axis in enumerate(axes):
                    choices=[]
                    for t,h,er in zip(axis,ht[i],errs[i],strict=True):
                        r=_minproj(er,direction)
                        if i==anchor:
                            htab=ht.copy()
                            htab[i]=[h]
                            opts=list(axes)
                            opts[i]=[t]
                            narrowed,_=_z(self.v,opts,htab,True)
                            for ix in columns:
                                loc=_project_error(narrowed,self.O[ix],self.r[q][ix])
                                gain=min(delta[ix]*v for v in loc) - min(delta[ix]*v for v in sy[ix])
                                r+=I*max(0,gain)
                        choices.append((h,_dot(self.v[i][t],direction)*I,r))
                    terms.append(choices)
                sol=_dual(terms,alpha,dl,dh,packet["multiplier"])
                d=dh if sol>=0 else dl
                val=int((sol*Q)//(I**5))
                unweighted=max(unweighted,int((sol*Q)//(d*Z)))
                weighted=max(weighted,val)
                witness["weighted"]=val
                expected[name]=witness
            expected.update(accepted=weighted>0,lower=unweighted,weighted=weighted)
            _check_keys(rec,expected)
        return True

    def accepts(self,axes,rivals,claims):
        """Authorize the listed directions only after full evidence validation."""
        self.verify(axes,rivals,claims)
        return all(r["weighted"]>0 for r in claims)
