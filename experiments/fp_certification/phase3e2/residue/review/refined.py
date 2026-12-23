"""Suffix-safe residue reduction with finite-symbol and prefix-lattice information.

The interface accepts one or two columns like residue.dot.solve. An exact
signed integer projection is optional. All witnesses name choices by offset.
No rounding library from the solver under review is imported.
"""
from .runtime import ref,I,MAX,need
from math import gcd


def pitch(x):
    return 1<<max(0,abs(x).bit_length()-24)


def coarsest(x):
    # Low bit for signed integers. 0 means a singleton/no restriction here.
    return abs(x)&-abs(x)


def band(l,h):
    return pitch(max(0,l,-h)),pitch(max(abs(l),abs(h)))


def validate(inputs,columns,signs):
    need(len(inputs)>0 and all(len(domain)>0 for domain in inputs),"empty finite product")
    need(columns and len(columns)==len(signs) and all(type(z) is int for z in signs),"projection")
    need(all(len(col)==len(inputs) for col in columns),"dimensions")
    for row in (*inputs,*columns):
        need(all(type(x) is int and abs(x)<=MAX and ref.rn(x)==x for x in row),"invalid binary32")


def _stage(l,h,stride,add):
    """Return a sufficient local period and an interval/congruence on the image.

    No future symbols have been combined at this point. stride=0 means the
    only possible prefix is l=h. period=0 requires exact equality of prefixes.
    """
    a,b=l+add,h+add
    x,y=ref.rn(a),ref.rn(b)
    small,g=band(a,b)
    if not stride:
        return 1,x,y,0
    if not add or (stride%g==0 and a%g==0):
        # The represented prefix plus zero, or all exact sums on the
        # largest lattice. This includes all integer subnormal-grid sums.
        return 1,x,y,stride
    # Every output is a multiple of at least this power of two.
    observed=band(x,y)[0] if x!=y else 0
    if small!=g:
        return 0,x,y,observed
    # Is there a genuine midpoint in the enclosing raw AP? Width one is
    # already covered above. All quantities below are integral grid units.
    half=g//2
    if stride>=g:
        can_tie=(a%g)==half
    else:
        first=a+(half-a)%g
        can_tie=first<=b and (first-a)%stride==0
    required=(2 if can_tie else 1)*g
    if stride%required==0:
        # All allowable prefixes differ by a translation period.
        return 1,x,y,stride if x!=y else 0
    if stride==g and can_tie:
        # The raw AP consists of midpoints. Every rounded value is an
        # even multiple of g, even when it reaches the next binade.
        observed=2*g if x!=y else 0
    return required,x,y,observed


def schedule(rows):
    """rows[i] is the set of already rounded products for one column."""
    estimates=[(0,0,0)]
    local=[]
    for vals in rows:
        l,h,s=estimates[-1]
        edges=[_stage(l,h,s,t) for t in set(vals)]
        low=min(row[1] for row in edges)
        high=max(row[2] for row in edges)
        step=0
        for _,left,right,stride in edges:
            step=gcd(step,stride,left-low,right-low)
        step=coarsest(step)
        need((not step)==(low==high),"bad reachability lattice")
        estimates.append((low,high,step))
        local.append(max(z[0] for z in edges) if all(z[0] for z in edges) else 0)
    current=1
    after=[None]*len(rows)
    for t in reversed(range(len(rows))):
        after[t]=current
        modulus=max(current,local[t]) if current and local[t] else 0
        prior=estimates[t][2]
        current=1 if not prior or (modulus and prior>=modulus) else modulus
    return after,estimates,local


def prepare(inputs,columns,signs,compact):
    multipliers=[]
    programs=[]
    for dom,weights in zip(inputs,zip(*columns,strict=True),strict=True):
        projection=sum(v*s for v,s in zip(weights,signs,strict=True))
        terms={}
        for i,t in enumerate(dom):
            added=tuple(ref.rn(t*w,I) for w in weights)
            ideal=t*projection
            key=added if compact else (i,added)
            if key not in terms:
                terms[key]=(added,(ideal,i),(ideal,i))
            else:
                _,least,greatest=terms[key]
                terms[key]=(added,min(least,(ideal,i)),max(greatest,(ideal,i)))
        multipliers.append(tuple(terms.values()))
    for j in range(len(columns)):
        programs.append(schedule([[item[0][j] for item in ts] for ts in multipliers]))
    return multipliers,programs


def residual(inputs,columns,signs,choices):
    vector=[inputs[i][t] for i,t in enumerate(choices)]
    return sum(s*(ref.dot(vector,col)*I-sum(a*b for a,b in zip(vector,col,strict=True)))
               for s,col in zip(signs,columns,strict=True))


def solve(inputs,columns,*,signs=None,compact=True,cap=16384,limit=500000):
    """Expose independent argmin and argmax paths; do not confuse the representative."""
    if signs is None:
        need(len(columns) in (1,2),"explicit signs required")
        signs=(1,-1)[:len(columns)]
    validate(inputs,columns,signs)
    terms,program=prepare(inputs,columns,signs,compact)
    frontier={():((0,)*len(columns),0,0,(),())}
    widths=[]
    work=0
    full=0
    for i,choices in enumerate(terms):
        current={}
        moduli=tuple(rec[0][i] for rec in program)
        work+=len(choices)*len(frontier)
        full+=len(inputs[i])*len(frontier)
        need(work<=limit,"independent transition cap")
        for state,minimum,maximum,wlo,whi in frontier.values():
            for increments,small,large in choices:
                child=tuple(ref.rn(a+b) for a,b in zip(state,increments,strict=True))
                addend=I*sum(s*(a-b) for s,a,b in zip(signs,child,state,strict=True))
                candidate_min=minimum+addend-large[0]
                candidate_max=maximum+addend-small[0]
                key=tuple(a%b if b else a for a,b in zip(child,moduli,strict=True))
                if key in current:
                    rep,lo,hi,x,y=current[key]
                    if candidate_min<lo:lo,x=candidate_min,(*wlo,large[1])
                    if candidate_max>hi:hi,y=candidate_max,(*whi,small[1])
                    current[key]=(rep,lo,hi,x,y)
                else:
                    current[key]=(child,candidate_min,candidate_max,(*wlo,large[1]),(*whi,small[1]))
                    need(len(current)<=cap,"independent state cap")
        widths.append(len(current))
        frontier=current
    need(len(frontier)==1,"terminal bucket")
    _,lo,hi,x,y=next(iter(frontier.values()))
    need(residual(inputs,columns,signs,x)==lo and residual(inputs,columns,signs,y)==hi,
         "nonattaining witness")
    return (lo,hi),dict(states=widths,transitions=work,before_symbol_fold=full,
                        programs=program,minimum_witness=x,maximum_witness=y)
