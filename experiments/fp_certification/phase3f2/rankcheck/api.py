"""Typed entry point. Nothing is returned to the caller on a failed obligation."""
from .io import Weights,need
from .bounds import check_base
from .extensions import check_extension
from .native import runtime
from .exhibit import Request
from .rules import MODES
from contextlib import nullcontext


def verify(weight,base,*,expected=None,extension=None,requirement="bounds",
           root=None,budget=0,support=None,total=None,backend=None):
    need(requirement in ("bounds",*MODES),"unsupported claim")
    need((requirement=="bounds")== (extension is None),"missing or unexpected supplement")
    w=Weights(weight,expected)
    require_example=root is not None or total is not None
    need(root is not None or (budget==0 and support is None),"root required")
    request=Request(root,budget,support,total)
    with (runtime() if backend is None else nullcontext(backend)) as rt:
        model,b=check_base(w,base,rt,request.visit if require_example else None)
        ext=None
        if extension is not None:
            ext=check_extension(model,b,extension,requirement,request.supplement if require_example else None)
        extras=request.finish(model,b,ext is not None)
        outcome=dict(status="ACCEPT",claim=requirement,externally_pinned=expected is not None,
            weight=w.sha,shape=list(w.shape),domain=w.domain,base_sha=b.sha,base_bytes=b.bytes,
            cost=dict(b.cost),profile_work_bound=b.work,residual_inputs=b.debt,lower=b.lo,upper=b.hi,
            simultaneous_gap=b.gap,within_001pp=(b.gap*10000<=w.domain))
        if ext is not None:
            stat=ext["totals"]
            outcome.update(exact=stat[-1],actual_gap=stat[-2],supplement=ext["sha"],
               supplement_bytes=ext["bytes"],point_records=stat[3],support_records=stat[2],
               still_undecided_types=stat[4],state_duties=stat[5],budget_witnesses=stat[6],
               guaranteed_for={"all":"all_measures","sym":"symmetric_support_masses"}.get(
                   requirement,"uniform"),
               minimum_points=stat[3] if requirement in ("all","min","sym") else None)
        outcome.update(extras)
        return outcome
