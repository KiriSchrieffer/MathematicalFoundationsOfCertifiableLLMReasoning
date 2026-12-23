"""Projection and readout prefix bounds. All quantities use integer grid units.

The input interval Y is on the 2^-149 lattice. Products, radii and all
unnormalised output bounds below are in units of 2^-298. No last
accumulator rounding is performed unless explicitly requested as an
endpoint-only diagnostic.
"""
from dataclasses import dataclass

from ...phase3c import arithmetic as fp
from ...phase3c.checker import require
from ...phase3d2.half import half


I = fp.ONE
J = I * I


@dataclass(frozen=True)
class Prefix:
    raw: tuple        # exact product intervals
    products: tuple   # rounded product intervals
    before: tuple     # pre-addition intervals
    sums: tuple       # rounded sums, stopping before the last addition
    radius: tuple     # half-ULP accumulation bounds
    old_radius: int   # original 3D.2 output_loss


def column(source, col):
    """Outward prefix image, with no rounding of the last accumulation.

    A one-dimensional readout is treated analytically because its only
    rounded product would already be the final logit.
    """
    d = len(source)
    require(d and len(col) == d, "dimension mismatch")
    raw, products, before, sums, radius = [], [], [], [(0, 0)], []
    total_lo = total_hi = old = 0
    for i, ((l, u), a) in enumerate(zip(source, col, strict=True)):
        require(l <= u, "empty coordinate interval")
        l, u = sorted((l * a, u * a))
        raw.append((l, u))
        rad = half(max(-l, u))
        old += rad
        total_lo += l
        total_hi += u
        if i:
            old += half(max(-total_lo, total_hi) + old)
        if d > 1:
            p, q = fp.rn(l, I)*I, fp.rn(u, I)*I
        else:
            p, q = l-rad, u+rad
        products.append((p, q))
        x, y = sums[-1]
        pre = x+p, y+q
        before.append(pre)
        size = max(-pre[0], pre[1])
        radius.append(0 if i == 0 or size <= (1 << 23)*I else half(size))
        if i+1 < d:
            sums.append((fp.rn(pre[0], I)*I, fp.rn(pre[1], I)*I))
    return Prefix(tuple(raw), tuple(products), tuple(before), tuple(sums),
                  tuple(radius), old)


def _floor_step(pos):
    """Minimum lattice spacing in units 2^-149 at values >= pos."""
    return 1 << max(0, pos.bit_length() - 24)


def _grid(interval):
    l, u = interval
    return _floor_step(max(l, -u, 0) // I) * I


def _ceil(value, step):
    return -((-value)//step)*step


def compare(source, target_col, rival_col, target, rival):
    """Lower bound for the gap, retaining the common suffix coordinate.

    No final rounding, and no evaluation of any complete output vector.
    The optional exact endpoint diagnostic is deliberately separate.
    """
    d = len(source)
    require(d and len(target.before) == d and len(rival.before) == d,
            "prefix length")
    gap = cut = common = 0
    cut_start = gap_start = 0
    traces = []
    for i, ((l, u), m, j) in enumerate(zip(source, target_col, rival_col, strict=True)):
        shared = min(l*(m-j), u*(m-j))
        common += shared
        shared -= sum(half(max(-a,b)) for a,b in (target.raw[i],rival.raw[i]))
        separate = target.products[i][0] - rival.products[i][1]
        step = max(shared,separate) - target.radius[i] - rival.radius[i]
        partial = target.sums[i][0]-rival.sums[i][1]
        if partial>cut:
            cut,cut_start=partial,i
        if partial>gap:
            gap,gap_start=partial,i
        cut+=step
        gap+=step
        # Both values are binary32. At interior checkpoints the gap lies
        # on the common lattice, even when the columns have different signs.
        if i+1 < d:
            gap = _ceil(gap,min(_grid(target.sums[i+1]),_grid(rival.sums[i+1])))
        else:
            gap = _ceil(gap,I)
        traces.append((cut,gap))
    old = common - target.old_radius - rival.old_radius
    return dict(box=old, prefix=cut, lattice=gap, trace=traces,
                prefix_cut=cut_start,lattice_cut=gap_start)


def endpoint_gap(target, rival):
    """Post-hoc diagnostic only. Rounds the final operation at both endpoints.

    On singleton Y this *is* a targeted exact pair comparison. It is never
    included in the prefix or lattice bounds.
    """
    if len(target.raw)==1:
        return (fp.rn(target.raw[0][0],I)-fp.rn(rival.raw[0][1],I))*I
    return (fp.rn(target.before[-1][0],I)-fp.rn(rival.before[-1][1],I))*I
