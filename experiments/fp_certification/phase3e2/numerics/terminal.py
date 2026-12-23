"""Two-sided ordered interval terminal on a Cartesian token cell.

Only (r,s,v)=phase3c.arithmetic.front(w) and the listed directions are used.
This is a checker of a local obligation, not a counter of whole-domain mass.
Inputs are finite binary32 grid integers in units 2^-149, as in Phase 3C.
"""
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require

I=fp.ONE


def _same_nonnegative(a,b,scale):
    """0 <= a <= b. Check a common RNE cell via its right-hand midpoint."""
    unit=1<<max(0,(a//scale).bit_length()-24)
    step=unit*scale
    q=a//step
    edge=(2*q+1)*step
    if 2*a>edge or (2*a==edge and q&1):
        q+=1
        edge=(2*q+(2 if q==1<<24 else 1))*step
    return 2*b<edge or (2*b==edge and not q&1)


def compare(a,b,scale=1):
    """Return the sign of RN(a/scale)-RN(b/scale) in Phase 3C grid units.

    Never forms those two rounded logits. scale=1 for the final unrounded
    add, scale=I for the sole unrounded product in a one-coordinate model.
    """
    if (type(a) is not int or type(b) is not int or type(scale) is not int
            or scale<=0 or max(abs(a),abs(b))>fp.MAX*scale):
        raise ArithmeticError("unproved output range")
    if a==b:
        return 0
    left,right=(a,b) if a<b else (b,a)
    if left>=0:
        same=_same_nonnegative(left,right,scale)
    elif right<=0:
        same=_same_nonnegative(-right,-left,scale)
    else:
        same=2*max(-left,right)<=scale
    return 0 if same else (1 if a>b else -1)


def _form(source,col,stop=False):
    """Sign-select common box endpoints. If stop, leave the final op raw."""
    if stop and len(source)==1:
        a,b=source[0]
        x,y=a*col[0],b*col[0]
        return min(x,y),max(x,y)
    lo=hi=0
    for j,((a,b),w) in enumerate(zip(source,col,strict=True)):
        x,y=(a,b) if w>=0 else (b,a)
        lo+=fp.rn(x*w,I)
        hi+=fp.rn(y*w,I)
        if not stop or j+1<len(source):
            lo=fp.rn(lo)
            hi=fp.rn(hi)
    return lo,hi


def _box(w,front,axes):
    """Produce a sound y box even if the score maximum varies with the input."""
    residual,scores,values=front
    q=axes[-1][0]
    score=[[scores[q][i][t] for t in row] for i,row in enumerate(axes)]
    mlo=max(map(min,score))
    mhi=max(map(max,score))
    h=[]
    dl=dh=0
    for row in score:
        entries=[(fp.exp_neg(fp.rn(s-mhi)),fp.exp_neg(fp.rn(min(0,s-mlo)))) for s in row]
        h.append(entries)
        dl=fp.rn(dl+min(x for x,y in entries))
        dh=fp.rn(dh+max(y for x,y in entries))
    dl=max(I,dl)
    require(dl<=dh,"bad denominator")
    z=[(0,0)]*len(residual[q])
    for i,opts in enumerate(axes):
        probs=[(fp.rn(l*I,dh),fp.rn(u*I,dl)) for l,u in h[i]]
        for a,(low,high) in enumerate(z):
            lower=upper=None
            for t,(p,r) in zip(opts,probs,strict=True):
                b=values[i][t][a]
                x,y=(p*b,r*b) if b>=0 else (r*b,p*b)
                lower=x if lower is None else min(lower,x)
                upper=y if upper is None else max(upper,y)
            # RN commutes with finite min and max.
            z[a]=(fp.rn(low+fp.rn(lower,I)),fp.rn(high+fp.rn(upper,I)))
    y=[]
    for col,r in zip(zip(*w["O"],strict=True),residual[q],strict=True):
        x,u=_form(z,col)
        y.append((fp.rn(x+r),fp.rn(u+r)))
    return y


def decide(w,front,axes,rivals):
    """0 strict win, -1-j strict loss, 1+j certified top tie, None unknown.

    front is an external trusted result for w, not certificate-controlled.
    axes fix the final query and maximum token but need not fix the score
    maximum. Omitted rivals need their own strict-lower certificate.
    """
    n=len(w["E"])
    require(len(axes)==len(w["P"]) and len(axes[-1])==1 and
            all(len(a)>0 and len(a)==len(set(a)) and
                all(type(t) is int and 0<=t<n for t in a) for a in axes),"bad terminal cell")
    m=max(map(max,axes))
    require(max(map(min,axes))==m,"variable label")
    rivals=tuple(rivals)
    require(all(type(j) is int and 0<=j<n and j!=m for j in rivals) and
            all(a<b for a,b in zip(rivals,rivals[1:])),"unsorted or invalid rivals")
    if not rivals:
        return 0
    try:
        y=_box(w,front,axes)
        scale=I if len(y)==1 else 1
        def raw(c):
            return _form(y,[row[c] for row in w["U"]],stop=True)
        ml,mh=raw(m)
        tie=None
        weak=strict=True
        for j in rivals:
            lo,hi=raw(j)
            upper=compare(mh,lo,scale)
            if upper<0:
                return -1-j
            lower=compare(ml,hi,scale)
            if lower<0:
                weak=False
            if lower<=0:
                strict=False
            if lower==upper==0 and tie is None:
                tie=j
        if strict:
            return 0
        if weak and tie is not None:
            return 1+tie
        return None
    except ArithmeticError:
        return None
