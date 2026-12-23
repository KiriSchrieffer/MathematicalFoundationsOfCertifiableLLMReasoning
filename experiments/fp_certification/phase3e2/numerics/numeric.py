"""Additional lower bounds for Cartesian cells of the frozen graph F.

Numeric(w).prove(axes, rivals) returns a list of dicts in the order of rivals.
Both 'lower' and 'weighted' are floors at 2^-40. Acceptance is based on
strictly positive 'weighted'; 'lower' may round down to a nonpositive tick.
No F0, old certificate or list of missed examples is imported here.
"""
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require
from ...phase3d2 import half
from . import prefix,signed,dual


I = fp.ONE
J = I*I
BITS = 40


def _floor(x,unit):
    return int((x*(1<<BITS))//unit)


def _record(solution):
    # The multiplier itself has scale I^4. It can be replayed with no search.
    lam=solution.multiplier
    return dict(multiplier=[lam.numerator,lam.denominator],
                weighted=_floor(solution.value,I**5))


class Numeric:
    def __init__(self, w, *, bound=None, mode="adaptive", max_columns=None):
        require(mode in ("prefix","adaptive","full"),"unknown route")
        self.base = bound if bound is not None else half.Bound(w)
        if bound is not None:
            require(bound.matrix==w["O"] and bound.U==list(zip(*w["U"],strict=True)),
                    "projection tables inconsistent")
        self.w = w
        self.mode=mode
        d=len(self.base.O)
        self.columns=d//2 if max_columns is None else max_columns
        require(type(self.columns) is int and 0<=self.columns<d,"invalid projection budget")

    def prove(self, axes, rivals=None):
        info = self.base.envelope(axes)
        m = info["m"]
        cols = self.base.U
        if rivals is None:
            rivals = [j for j in range(len(cols)) if j!=m]
        require(bool(rivals) and len(rivals)==len(set(rivals)) and
                all(type(j) is int and 0<=j<len(cols) and j!=m for j in rivals),
                "invalid rival selection")
        y = info["y"]
        tm = prefix.column(y,cols[m])
        result = []
        context=None
        multi=any(len(row)>1 for row in axes)
        for j in rivals:
            cj = prefix.column(y,cols[j])
            c = prefix.compare(y,cols[m],cols[j],tm,cj)
            best = max(c[k] for k in ("box","prefix","lattice"))
            weighted = best*(info["dmin"] if best >= 0 else info["dmax"])
            lower=_floor(best,J)
            tick=_floor(weighted,I*J)
            row=dict(rival=j,prefix_cut=c["prefix_cut"],lattice_cut=c["lattice_cut"],
                     **{k:_floor(c[k],J) for k in ("box","prefix","lattice")})
            if self.mode=="full" or (self.mode=="adaptive" and tick<=0 and multi):
                if context is None:
                    context=signed.make(self.base,axes,info)
                opt=signed.score(self.base,context,j)
                row["dual"]=_record(opt)
                d=info["dmax"] if opt.value>=0 else info["dmin"]
                lower=max(lower,_floor(opt.value,(I**4)*d))
                tick=max(tick,row["dual"]["weighted"])
                if multi and self.columns and (tick<=0 or self.mode=="full"):
                    anchor,columns=signed.select(self.base,context,j,self.columns)
                    layers,a=signed.focused_terms(self.base,context,j,anchor,columns)
                    opt=dual.solve(layers,a,info["dmin"],info["dmax"],
                                   self.base.ends,self.base.scale)
                    row["focus"]=dict(_record(opt),anchor=anchor,columns=columns)
                    d=info["dmax"] if opt.value>=0 else info["dmin"]
                    lower=max(lower,_floor(opt.value,(I**4)*d))
                    tick=max(tick,row["focus"]["weighted"])
            result.append(dict(row,lower=lower,weighted=tick,accepted=tick>0))
        return result
