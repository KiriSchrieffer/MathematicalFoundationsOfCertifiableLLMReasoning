"""Outward dyadic tables for the four Phase 3D bounds.

Kernel builds the exact binary32 front end and its range witness. All products
below are of Python integers, including the NumPy object-array matrix products.
Only after rounding down signals or up loss bounds are the tables narrowed
to native int64. The off-diagonal directions are computed before rounding.
"""
import numpy as np

from experiments.fp_certification.phase3c.checker import Kernel, ONE


def _ticks(values, shift, upper=False):
    """Round exact values/2**shift in the requested direction, checking int64."""
    if shift < 0:
        result = values << (-shift)
    elif upper:
        result = -((-values) >> shift)
    else:
        result = values >> shift
    # Each object is a Python int. PyLong -> np.int64 raises on overflow.
    return np.ascontiguousarray(result, dtype=np.int64)


def coefficients(w, bits=44):
    """Return a,b,C,E of PROOFS (9)-(10) and the single-column variants.

    a,C axes (q,m,j), b,E axes (m,i,t,j), acol,Ccol axes (q,j),
    bcol,Ecol axes (i,t,j). Each integer tick represents 2**-bits.
    scores is the original Python list of binary32 grid integers, 2**-149.
    """
    if type(bits) is not int or not 1 <= bits <= 62:
        raise ValueError("expected an integer scale between 1 and 62 bits")
    kernel = Kernel(w)
    k, v, d = kernel.k, kernel.v, kernel.d
    c = kernel.coeff
    # c[0] = L / ONE**2. All error coefficients c already include the
    # appropriate powers of ONE, but are still scaled by the common L.
    scale = c[0] * ONE**2
    if scale <= 0 or scale & (scale-1):
        raise ArithmeticError("unexpected non-dyadic coefficient scale")
    err_shift = scale.bit_length() - 1 - bits
    U = np.array(w["U"], dtype=object)
    abs_U = abs(U)
    r = np.array(kernel.r, dtype=object)
    R = abs(r)
    VO = np.array(kernel.vo, dtype=object).reshape(k*v, d)
    Z = np.array(kernel.z, dtype=object).reshape(k*v, d)
    by = np.array(c[7:7+d], dtype=object)
    gd_by = np.array(c[7+d:], dtype=object)

    # Exact raw signals have two (respectively three) factors of ONE.
    raw_a = r @ U
    raw_b = VO @ U
    mag_a = R @ abs_U
    mag_b = Z @ abs_U
    # Ccol: B_y |U_j| + gamma_d (|r|+B_y)|U_j| + tau_d.
    # Ecol: (kappa + gamma_d (1+kappa)) Z |U_j|.
    abs_part = c[2]*mag_a + gd_by @ abs_U
    col_c = c[1]*mag_a + by @ abs_U + abs_part
    col_e = (c[5]+c[6])*mag_b
    out = dict(scores=kernel.scores,
               acol=_ticks(raw_a, 298-bits),
               bcol=_ticks(raw_b, 447-bits).reshape(k, v, v),
               Ccol=_ticks(2*col_c + c[3], err_shift+1, True),
               Ecol=_ticks(col_e, err_shift, True).reshape(k, v, v))
    a = np.zeros((v, v, v), dtype=np.int64)
    C = np.zeros_like(a)
    b = np.zeros((v, k*v, v), dtype=np.int64)
    E = np.zeros_like(b)
    for m in range(v-1):
        idx = slice(m+1, v)
        da = raw_a[:, m:m+1] - raw_a[:, idx]
        db = raw_b[:, m:m+1] - raw_b[:, idx]
        # A negative signal must also be floored; negating a floor is unsafe.
        a[:, m, idx] = _ticks(da, 298-bits)
        a[:, idx, m] = _ticks(-da, 298-bits)
        b[m, :, idx] = _ticks(db, 447-bits)
        b[idx, :, m] = _ticks(-db, 447-bits).T
        # Only losses are symmetric under exchanging target and rival.
        delta = abs(U[:, m:m+1]-U[:, idx])
        pair_c = (c[1]*(R @ delta) + by @ delta
                  + abs_part[:, m:m+1] + abs_part[:, idx] + c[3])
        pair_e = c[5]*(Z @ delta) + c[6]*(mag_b[:, m:m+1] + mag_b[:, idx])
        C[:, m, idx] = _ticks(pair_c, err_shift, True)
        C[:, idx, m] = C[:, m, idx]
        E[m, :, idx] = _ticks(pair_e, err_shift, True)
        E[idx, :, m] = E[m, :, idx].T
    out.update(a=a, b=b.reshape(v, k, v, v), C=C, E=E.reshape(v, k, v, v))
    return out
