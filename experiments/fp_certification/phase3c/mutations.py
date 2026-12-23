"""Replay invalid proofs without touching the archived model or any real certificate."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import argparse
import json

from . import arithmetic, checker
from .certificate import canonical, serialize, verify
from .propose import propose


def audit():
    I = arithmetic.ONE
    # q=m=3. Direct-path coefficient is negative, the two low values dominate.
    w = dict(E=[[2*I], [3*I], [4*I], [-I]], P=[[0], [0], [0]], Q=[[I]],
             K=[[-I]], V=[[I]], O=[[I]], U=[[0, 0, 0, I]])
    group = (3, 3, 2, [0, 1, 2])
    raw = serialize(w, propose(w, [group]))
    report = verify(w, raw)
    if (report["certified"], report["branches"]) != (9, 3):
        raise RuntimeError("invalid positive control")
    src = json.loads(raw)
    verdicts = {}

    def reject(label, payload, weights=w):
        try:
            verify(weights, payload)
        except checker.Invalid as exc:
            verdicts[label] = str(exc)
            return
        raise AssertionError(f"invalid proof accepted: {label}")

    def mutate(label, edit):
        obj = deepcopy(src)
        edit(obj, obj["groups"][0], obj["groups"][0][4])
        reject(label, canonical(obj))

    mutate("graph_order", lambda doc, g, b: doc.update(graph="pairwise-fma"))
    mutate("wrong_precision", lambda doc, g, b: doc.update(unit_exponent=-39))
    mutate("different_domain", lambda doc, g, b: doc.update(shape=[4,4,1]))
    mutate("duplicate_group", lambda doc, g, b: doc["groups"].append(g))
    mutate("illegal_query", lambda doc, g, b: g.__setitem__(0, -1))
    mutate("illegal_low_token", lambda doc, g, b: g[3].__setitem__(0, -1))
    mutate("duplicate_token", lambda doc, g, b: g[3].__setitem__(0, 1))
    mutate("zero_count_sentinel", lambda doc, g, b: g.__setitem__(2, 0))
    mutate("bool_as_count", lambda doc, g, b: b[0].__setitem__(1, True))
    mutate("fake_exp_table", lambda doc, g, b: doc.update(exponentials=[1,1]))
    mutate("missing_rival", lambda doc, g, b: b[0][2].pop())
    mutate("zero_bound", lambda doc, g, b: b[0][2].__setitem__(0, 0))
    mutate("negative_bound", lambda doc, g, b: b[0][2].__setitem__(0, -1))
    mutate("shifted_maximum", lambda doc, g, b: b[0].__setitem__(0, b[0][0] - 1))
    mutate("duplicate_maximum", lambda doc, g, b: b[0].__setitem__(0, b[1][0]))

    def omit_pivot(_, group, branches):
        branches[0][1] += branches.pop()[1]

    def change_population(_, group, branches):
        branches[0][1] += 1
        branches[1][1] -= 1

    mutate("omitted_maximum_same_total", omit_pivot)
    mutate("false_multiplicity_same_total", change_population)
    changed = deepcopy(w)
    changed["K"][0][0] = 0
    reject("different_weight", raw, changed)
    # Rebind a stale proof to other model bytes. Hash validation alone is insufficient.
    reject("stale_proof_rebound", serialize(changed, src["groups"]), changed)
    reject("duplicate_field", b'{"groups":[],' + raw[1:])
    reject("nonfinite", raw.replace(b"-40", b"NaN", 1))
    reject("float_literal", raw.replace(b"-40", b"-40.0", 1))
    reject("truncated", raw[:-1])

    exact = checker.Kernel(w)
    truth = exact.evaluate(*group)
    M = min(truth)
    limit = truth[M][1][0]
    mutate("one_tick_above_exact_floor", lambda doc, g, b: b[0][2].__setitem__(0, limit+1))

    # Simulate faulty calculation at the producer. Never patch the verifier.
    def send_fault(label, faulty):
        obj = deepcopy(src)
        for branch in obj["groups"][0][4]:
            pivot = branch[0]
            for j, bound in enumerate(faulty[pivot][1]):
                if bound > truth[pivot][1][j]:
                    branch[2][j] = bound
                    reject(label, canonical(obj))
                    return
        raise AssertionError(f"vacuous mutation: {label}")

    wrong = checker.Kernel(w)
    wrong.ends = [(lo, lo) for lo, hi in wrong.ends]
    send_fault("wrong_endpoint_for_negative_alpha", wrong.evaluate(*group))
    # Zero out only the negative residual-bearing last slot. Replacing every
    # exponential by 1 in this example would *decrease* the alleged bound.
    with patch.object(checker, "exp_neg", lambda x: 0 if x <= -3*I else arithmetic.exp_neg(x)):
        fake_exp = checker.Kernel(w).evaluate(*group)
    send_fault("overstated_by_fake_exponentials", fake_exp)

    weaker = deepcopy(src)
    for _, _, lower in weaker["groups"][0][4]:
        lower[:] = [1]*len(lower)
    if verify(w, canonical(weaker))["certified"] != 9:
        raise AssertionError("valid conservative claim rejected")
    matched = deepcopy(src)
    for branch in matched["groups"][0][4]:
        branch[2] = list(truth[branch[0]][1])
    if verify(w, canonical(matched))["certified"] != 9:
        raise AssertionError("exact floor rejected")
    # A tie is not a positive certificate, even when the ordinary argmax would succeed.
    tied = deepcopy(w)
    tied["U"] = [[0,0,0,0]]
    reject("all_logits_tie", serialize(tied, weaker["groups"]), tied)

    # Unknown numerical status must propagate, even if the input certificate is valid.
    with patch.object(checker, "exp_neg", side_effect=arithmetic.Unresolved("test budget exhausted")):
        try:
            verify(w, raw)
        except arithmetic.Unresolved:
            pass
        else:
            raise AssertionError("unresolved edge was silently dropped")
    directory = Path(__file__).parent
    sources = {name: sha256((directory / name).read_bytes()).hexdigest()
               for name in ("arithmetic.py", "certificate.py", "checker.py", "mutations.py", "propose.py")}
    return dict(status="passed", invalid_rejected=len(verdicts), rejected=verdicts,
                positive_controls=["proposal", "weaker_lower_bound", "exact_floor"],
                unresolved="propagated", source_sha256=sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    path = parser.parse_args().output
    output = json.dumps(audit(), indent=2) + "\n"
    if path:
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(output)
    print(output)
