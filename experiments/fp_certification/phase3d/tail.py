"""Post hoc, F0-selected singleton tail audit. No published coverage.

Fix the actual rounded z (attention value) or y (post-residual vector).
Certify the remaining operations before calling the full binary32 graph.
All scalars are integers in units 2**-bits. No host floating arithmetic
enters a decision. Run from the workspace root with python -B -m
experiments.fp_certification.phase3d.tail.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path

from ..phase3c import arithmetic as fp
from ..phase3c.checker import OLD, load_official, require
from .near import digest, read, RESULTS

HERE = Path(__file__).resolve().parent
NAMES = ("z_gamma", "z_half", "y_original", "y_gamma", "y_half", "y_rounded_products")
DIM = 32
CENTERS = (447,447,298,298,298,298)
UNIT = fp.ONE


def half(bound, bits):
    """Output half an ulp at a nonnegative upper bound on magnitude."""
    if not (0 <= bound <= fp.MAX << (bits - 149)):
        raise ArithmeticError("cannot exclude an overflowing operation")
    return 0 if not bound else 1 << max(bits-150, bound.bit_length()-25)


@lru_cache(maxsize=None)
def constants(bits, original):
    n = 2*DIM if original else DIM
    power = 24*n
    base = (1 << 24)+1
    coeff = base**n - (1 << power)
    tau = n * base**(n if original else n-1) << (bits-150 if original else bits-126)
    return coeff, tau, power


def gamma(mass, bits, original=False):
    """Upper tick of gamma_d*mass + tau_d with the PROOFS (4) constants."""
    c, t, p = constants(bits, original)
    return -((-(c*mass+t)) >> p)


def dot_envelope(row, column, bits, uncertainty=None, rounded_products=False):
    """Exact center, absolute mass, input variation and rounding variation.

    At prefix i, bound the argument of the addition by the magnitude of
    the exact prefix plus input errors and every rounding error so far.
    Products are evaluated exactly as real numbers unless explicitly fixed.
    """
    center = mass = variation = rounding = 0
    for i, (x,w) in enumerate(zip(row, column, strict=True)):
        val = x*w
        if rounded_products:
            require(bits == 298 and uncertainty is None, "invalid product refinement")
            val = fp.rn(val, UNIT)*UNIT
        change = 0 if uncertainty is None else uncertainty[i]*abs(w)
        magnitude = abs(val)+change
        center += val
        mass += magnitude
        variation += change
        if not rounded_products:
            rounding += half(magnitude, bits)
        # Addition to +0 is exact. Subsequent addends are also binary32.
        if i:
            rounding += half(abs(center)+variation+rounding, bits)
    return center, mass, variation, rounding


def bound_all(z, r, O, U):
    """The credential path here uses no rounded final logits."""
    # z is fixed. Precompute the exact, unrounded output projection centers
    # plus r. Each center has scale 2^-298. Track two distinct radius vectors.
    ystar, yg, yh = [], [], []
    for skip, col in zip(r,O,strict=True):
        dot, mass, _, rem = dot_envelope(z, col, 298)
        center = dot + skip*UNIT
        g = gamma(mass, 298)
        ystar.append(center)
        yg.append(g - ((-(abs(center)+g)) >> 24))
        yh.append(rem + half(abs(center)+rem, 298))
    # Second diagnostic starts with actual rounded y, no final readout.
    y = fp.add(r,[fp.dot(z,col) for col in O])
    for x,c,g,h in zip(y,ystar,yg,yh,strict=True):
        require(abs(x*UNIT-c) <= min(g,h), "post-residual enclosure")
    by_method = [[] for _ in NAMES]
    for col in U:
        center, _, variation, err = dot_envelope(ystar,col,447,yh)
        # gamma rounding for the z-start variant uses its own y radius.
        var_g = sum(t*abs(w) for t,w in zip(yg,col,strict=True))
        mass_g = var_g + sum(abs(a*b) for a,b in zip(ystar,col,strict=True))
        by_method[0].append((center, var_g, gamma(mass_g,447)))
        by_method[1].append((center, variation, err))
        cy, mass, _, ry = dot_envelope(y,col,298)
        by_method[2].append((cy,0,gamma(mass,298,True)))
        by_method[3].append((cy,0,gamma(mass,298)))
        by_method[4].append((cy,0,ry))
        cp, _, _, rp = dot_envelope(y,col,298,rounded_products=True)
        by_method[5].append((cp,0,rp))
    return by_method, (yg,yh,None,None,None,None)


def claims(target, by_method, radii, U):
    result = []
    for row, radius in zip(by_method,radii,strict=True):
        bounds = {}
        for j in range(len(U)):
            if j == target:
                continue
            variation = 0 if radius is None else sum(
                e*abs(a-b) for e,a,b in zip(radius,U[target],U[j],strict=True))
            signal = row[target][0]-row[j][0]
            loss = variation + row[target][2]+row[j][2]
            bounds[j] = (signal-loss, signal, loss)
        result.append(bounds)
    return result


def audit(seed, records):
    w = load_official(seed)
    # front() runs the complete a priori range check for this model.
    rows, scores, values = fp.front(w)
    O = list(zip(*w["O"],strict=True))
    U = list(zip(*w["U"],strict=True))
    output = []
    for row in records:
        x = row[:4]
        m, q = max(x), x[-1]
        s = [scores[q][i][t] for i,t in enumerate(x)]
        h = [fp.exp_neg(fp.rn(a-max(s))) for a in s]
        den = 0
        for a in h:
            den = fp.rn(den+a)
        p = [fp.rn(a*UNIT,den) for a in h]
        z = fp.linear(p,[values[i][t] for i,t in enumerate(x)])
        evidence, radii = bound_all(z,rows[q],O,U)
        bounds = claims(m, evidence,radii,U)

        # Validation only. These logits do not enter any envelope or choice.
        logits = fp.forward(w,x)
        rival = max((i for i in range(64) if i!=m),key=logits.__getitem__)
        gap = Fraction(logits[m]-logits[rival], UNIT)
        require(gap>0 and str(gap)==row[5] and rival==row[4], "wrong F0 input")
        details = {}
        for method,bits,cols,margins in zip(NAMES,CENTERS,evidence,bounds,strict=True):
            for j,(center,variation,err) in enumerate(cols):
                val = logits[j] << (bits-149)
                require(abs(center-val) <= variation+err, "logit outside envelope")
                if j!=m:
                    amount = (logits[m]-logits[j]) << (bits-149)
                    require(abs(margins[j][1]-amount) <= margins[j][2], "pair outside envelope")
            j = min(margins, key=lambda c:margins[c][0])
            lb,signal,loss = margins[j]
            details[method] = (j, lb, signal, loss)
        output.append((x,str(gap),row[9]>0,details))
    return output


def summarize(rows):
    return dict(inputs=len(rows), original_F4=sum(ok for _,_,ok,_ in rows),
                by_method={name:dict(passed=sum(d[name][1]>0 for x,g,ok,d in rows),
                    recovered=sum(not ok and d[name][1]>0 for x,g,ok,d in rows),
                    lost=sum(ok and d[name][1]<=0 for x,g,ok,d in rows),
                    unresolved=sum(d[name][1]<=0 for x,g,ok,d in rows)) for name in NAMES})


def compact(rows):
    return [[*x,gap,ok,*[(d[key][1]<<80)//(1<<bits)
                        for key,bits in zip(NAMES,CENTERS,strict=True)]] for x,gap,ok,d in rows]


def witness(row):
    x,gap,ok,details = row
    record = dict(x=x, F0_gap=gap, original_F4=ok, methods={})
    for name,bits in zip(NAMES,CENTERS,strict=True):
        j,lb,signal,loss = details[name]
        record["methods"][name]=dict(rival=j, bits=bits, signal=signal, loss=loss,
                                    lower=lb, lower_decimal=lb/(1<<bits))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=RESULTS/"tail.json")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    require(not args.output.exists() and 1<=args.workers<=8,"use a new output and 1 to 8 workers")
    old = read(RESULTS/"near.json")
    jobs = []
    for name,signature in old["sources"].items():
        require(digest(HERE/name)==signature,"near source changed")
    for model in old["models"]:
        seed = model["seed"]
        require(model["model_sha256"] == digest(OLD/f"models/4-64-{seed}.npz"),"model digest")
        jobs.append((seed, model["raw_rows"]))
    jobs.append((123,old["models"][0]["special"]["raw_rows"]))
    # Distribute the largest seed across workers; keep deterministic row order.
    result = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        starts = []
        for seed,rows in jobs:
            starts.append([pool.submit(audit,seed,rows[i:i+550]) for i in range(0,len(rows),550)])
        for (seed,_),blocks in zip(jobs,starts,strict=True):
            rows = [r for block in blocks for r in block.result()]
            print(seed,summarize(rows),flush=True)
            result.append(rows)
    ordinary = [row for batch in result[:-1] for row in batch]
    special = result[-1]
    stats = summarize(ordinary)
    require(stats["inputs"]==2346 and stats["original_F4"]==2225 and len(special)==45, "scope")
    source = ["tail.py","near.py","results/near.json","../phase3c/arithmetic.py","../phase3c/checker.py"]
    report = dict(scope="Post hoc F0-selected singletons. No credit toward group coverage.",
        sources={s:digest(HERE/s) for s in source}, methods=NAMES,
        raw_columns=["x0","x1","x2","x3","F0_gap","original_F4_pass"]+[n+"_floor80" for n in NAMES],
        summary=stats, inputs_checked_including_repeated_special=len(ordinary)+len(special),
        logits_checked_per_method=64*(len(ordinary)+len(special)),
        pairs_checked_per_method=63*(len(ordinary)+len(special)),
        models=[dict(seed=seed,summary=summarize(rows),raw=compact(rows))
                for (seed,_),rows in zip(jobs[:-1],result[:-1],strict=True)],
        special=dict(seed=123,refine_index_zero_based=9614,summary=summarize(special),
                     raw=compact(special),bottleneck=witness(next(r for r in special if r[0]==[22,22,23,20]))))
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(report,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
    print("overall",stats)


if __name__=="__main__":
    main()
