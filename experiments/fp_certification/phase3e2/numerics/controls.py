"""Deterministic numerical ablations at a supplied product cell, no labels.

Controls(w).evaluate(axes, rivals) returns one record per requested direction.
These are diagnostics, not a production authorization path. A record's scores
are signed integer lower bounds in 2^-40 units of D times the true logit gap.
Each modified arithmetic routine lives in a private namespace. The frozen
modules and the rest of the process are never monkeypatched.
"""
from types import FunctionType, SimpleNamespace
from ...phase3c.checker import require,dot
from ...phase3d2 import half
from ...phase3d2.ablation import mixed
from . import signed,prefix,dual,numeric,verify

I=half.I
UNIT=I**5
SCALE=1<<40


def _copy(fn,ns):
    new=FunctionType(fn.__code__,ns,fn.__name__,fn.__defaults__,fn.__closure__)
    new.__kwdefaults__=fn.__kwdefaults__
    return new


def _isolate(mod,**overrides):
    ns=vars(mod).copy()
    for name,obj in vars(mod).items():
        if type(obj) is FunctionType and obj.__module__==mod.__name__:
            ns[name]=_copy(obj,ns)
    ns.update(overrides)
    return ns


def _proxy(obj):
    ns=_isolate(half,half=mixed)
    kind=type("RelativeBound",(half.Bound,),{
        k:_copy(getattr(half.Bound,k),ns) for k in ("prove","envelope")})
    other=kind.__new__(kind)
    other.__dict__.update(vars(obj))
    return other


def _signed_variant(*,sym_mul=False,sym_add=False,wide_mul=False,wide_add=False,
                    no_cond=False,old_output=False,relative=False):
    changes={}
    def unsigned(fn):
        def run(*args):
            lo,hi=fn(*args)
            u=max(-lo,hi)
            return -u,u
        return run
    if sym_mul:
        changes["_mul_error"]=unsigned(signed._mul_error)
    if sym_add:
        changes["_add_error"]=unsigned(signed._add_error)
    if wide_mul:
        def mul(l,h,w):
            u=half.half(max(abs(l*w),abs(h*w)))
            return -u,u
        changes["_mul_error"]=mul
    if wide_add:
        def add(l,h,x,y):
            s=max(abs(l+x),abs(h+y))
            u=0 if s<=1<<23 else half.half(s*I)
            return -u,u
        changes["_add_error"]=add
    if no_cond:
        def unconditional(smalls,bigs,slot,h):
            return signed._conditional(smalls,bigs,-1,h)
        changes["_conditional"]=unconditional
    if old_output:
        def readout(src,col,*,output=False):
            if output:
                u=half.output_loss(src,col)
                return None,(-u,u)
            return signed.projection(src,col)
        changes["projection"]=readout
    if relative:
        changes["half"]=mixed
        # The native add_error computes g/2 from the integer lattice. Replace
        # this radius only where the original routine returns an unsigned
        # half-ULP fallback rather than a signed lattice calculation.
        def rel_add(l,h,x,y):
            a,b=l+x,h+y
            size=max(-a,b)
            if a!=b and size>1<<23 and signed.step(a,b)!=signed.spacing(size):
                u=mixed(size*I)
                return -u,u
            return signed._add_error(l,h,x,y)
        changes["_add_error"]=rel_add
    return SimpleNamespace(**_isolate(signed,**changes))


def _prior(base,axes,info,j,level):
    """Uniform symmetric H terms with configurable common error projection."""
    q,m=info["q"],info["m"]
    cols=base.U
    delta=[a-b for a,b in zip(cols[m],cols[j],strict=True)]
    w=[dot(row,delta) for row in base.matrix]
    if level=="common":
        out=list(map(abs,delta))
        proj=list(map(abs,w))
    elif level=="separate":
        out=[abs(a)+abs(b) for a,b in zip(cols[m],cols[j],strict=True)]
        proj=[abs(dot(row,cols[m]))+abs(dot(row,cols[j])) for row in base.matrix]
    elif level=="absolute":
        out=[abs(a)+abs(b) for a,b in zip(cols[m],cols[j],strict=True)]
        proj=[dot(map(abs,row),out) for row in base.matrix]
    else:
        raise ValueError("invalid projection")
    fixed=dot(info["rz"],proj)+dot(info["ry"],out)*I
    fixed+=sum(half.output_loss(info["y"],cols[c])*I**2 for c in (m,j))
    alpha=dot(base.r[q],delta)*I**2-fixed
    terms=[[(h,dot(base.v[i][t],w)*I,-dot(z,proj))
           for t,h,z in zip(a,info["h"][i],info["terms"][i],strict=True)]
           for i,a in enumerate(axes)]
    return terms,alpha


def _compare(layers,a,lo,hi,sol):
    """Direct value of the *same* dual at lambda=0, alpha, min Gamma."""
    scale=1<<(24*(len(layers)-1))
    u=1<<24
    def value(lam):
        s=u-(1 if lam>=0 else -1)
        return min(D*(a-lam)*scale+sum(
            min((h*b+c*D)*scale+lam*h*(s**p)*(u**(len(layers)-1-p)) for h,b,c in layer)
            for layer,p in zip(layers,[len(layers)-max(1,i) for i in range(len(layers))],strict=True))
            for D in (lo,hi))
    zero=value(0)
    three=max(zero,value(a),value(a+sum(min(c for h,b,c in layer) for layer in layers)))
    target=sol.value
    require(zero<=three<=target*scale,"multiplier ordering")
    return (zero*SCALE)//(scale*UNIT),(three*SCALE)//(scale*UNIT),three<target*scale


def _adaptive(first,second,third,multi):
    if first>0 or not multi:
        return first
    return max(first,second) if second>0 else max(first,second,third)


def _record(name,inputs,info,base,scores,witnesses=None):
    lo,hi=info["dmin"],info["dmax"]
    layers,a=inputs
    answer=dual.solve(layers,a,lo,hi,base.ends,base.scale)
    lam=answer.multiplier
    frac=[lam.numerator,lam.denominator]
    value=verify._dual(layers,a,lo,hi,frac)
    require(value==answer.value,"independent multiplier")
    scores[name]=int((value*SCALE)//UNIT)
    if witnesses is not None:
        zero,three,strict=_compare(layers,a,lo,hi,answer)
        scores[name+"_zero"]=zero
        scores[name+"_three"]=three
        witnesses[name]=dict(multiplier=frac,strict=strict)


def _first(mod,info,base,j):
    y=info["y"]
    target=base.U[info["m"]]
    rival=base.U[j]
    data=mod.compare(y,target,rival,mod.column(y,target),mod.column(y,rival))
    best=max(data[k] for k in ("prefix","box","lattice"))
    return (best*(info["dmin"] if best>=0 else info["dmax"])*SCALE)//I**3


class Controls:
    """Paired local variants with frozen input sets, columns and axis choices."""
    def __init__(self,w,*,bound=None):
        self.full=numeric.Numeric(w,bound=bound,mode="full")
        self.base=self.full.base
        self.relative=_proxy(self.base)
        self.rel_prefix=SimpleNamespace(**_isolate(prefix,half=mixed))
        self.variants={name:_signed_variant(**options) for name,options in (
            ("relative",dict(relative=True)),
            ("add_symmetric",dict(sym_add=True)),
            ("mul_symmetric",dict(sym_mul=True)),
            ("both_symmetric",dict(sym_add=True,sym_mul=True)),
            ("mul_wide",dict(wide_mul=True)),
            ("add_wide",dict(wide_add=True)),
            ("no_condition",dict(no_cond=True)),
            ("old_output",dict(old_output=True)))}

    def evaluate(self,axes,rivals=None):
        detail=self.full.prove(axes,rivals)
        base=self.base
        n=any(len(a)>1 for a in axes)
        rows=base.prove(axes,rivals)
        other=self.relative.prove(axes,rivals)
        info=base.envelope(axes)
        mixed_info=self.relative.envelope(axes)
        context=signed.make(base,axes,info)
        variants={}
        result=[]
        for old,alt,rec in zip(rows,other,detail,strict=True):
            j=old["rival"]
            scores={"H":old["weighted"],"H_mixed":alt["weighted"]}
            scores.update({"H_"+t:old[t] for t in ("uniform","ranged","coupled")})
            witnesses={}
            for level in ("common","separate","absolute"):
                name="H_opt" if level=="common" else "H_"+level
                _record(name,_prior(base,axes,info,j,level),info,base,scores,
                        witnesses if level=="common" else None)
            require(scores["H_opt_three"]>=scores["H"]>=scores["H_mixed"] and
                    scores["H_opt"]>=scores["H_separate"]>=scores["H_absolute"],
                    "H domination")
            _record("S",signed.terms(base,context,j),info,base,scores,witnesses)
            require(scores["S"]==rec["dual"]["weighted"],"signed dual")
            anchor=None
            columns=[]
            if n and self.full.columns:
                anchor,columns=signed.select(base,context,j,self.full.columns)
            def terms(mod,c,cols):
                if not cols:
                    return mod.terms(base,c,j)
                return mod.focused_terms(base,c,j,anchor,cols)
            _record("F",terms(signed,context,columns),info,base,scores,witnesses)
            require(scores["F"]==(rec.get("focus") or rec["dual"])["weighted"]>=scores["S"],
                    "focused dual")
            first=_first(prefix,info,base,j)
            scores["P"]=first
            scores["N"]=_adaptive(first,scores["S"],scores["F"],n)
            scores["N_zero"]=_adaptive(first,scores["S_zero"],scores["F_zero"],n)
            scores["N_three"]=_adaptive(first,scores["S_three"],scores["F_three"],n)
            scores["N_no_focus"]=_adaptive(first,scores["S"],scores["S"],n)
            for name,mod in self.variants.items():
                altinfo=mixed_info if name=="relative" else info
                if name not in variants:
                    variants[name]=mod.make(base,axes,altinfo)
                c=variants[name]
                _record("S_"+name,mod.terms(base,c,j),altinfo,base,scores)
                _record("F_"+name,terms(mod,c,columns),altinfo,base,scores)
                p=_first(self.rel_prefix,altinfo,base,j) if name=="relative" else first
                if name=="relative":
                    scores["P_relative"]=p
                scores["N_"+name]=_adaptive(p,scores["S_"+name],scores["F_"+name],n)
            for budget in (1,8,31):
                size=min(len(base.O)-1,budget) if n else 0
                pick=signed.select(base,context,j,size)[1] if size else []
                _record("F_"+str(budget),terms(signed,context,pick),info,base,scores)
            result.append(dict(rival=j,scores=scores,witnesses=witnesses,anchor=anchor,columns=columns))
        return result
