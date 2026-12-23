"""Assemble just the shared-column path into one translation unit.

No transformed source or stale binary is accepted from a caller. Every excerpt
is byte-preserved except for line endings, local include expansion, and a
pragma guarded by the one-copy construction.
"""
from pathlib import Path
from ...phase3c.checker import require
from ..scripts.restore import ROOT


def excerpt(s,left,right):
    require(s.count(left)==1 and s.count(right)==1,"ambiguous source delimiter")
    start=s.index(left)
    end=s.index(right)
    require(end>start,"source changed")
    return s[start:end]


def source():
    def read(filename):
        return (ROOT/filename).read_text(encoding="utf8")
    def header(path):
        return read(path).replace("#pragma once\n","")
    native=read("native.cpp")
    scale=read("scale/scale.cpp")
    compare=(ROOT.parent/"phase3d/compare.cpp").read_text(encoding="utf8")
    checks=read("verification/scale.cpp")
    segments=[
        "#include <limits>",
        native[:native.index("// x is a nonnegative")],
        excerpt(native,"constexpr int F=62;","inline uint32_t exp_gap"),
        excerpt(native,"struct Z {","EXPORT int gap_batch"),
        header("fast/local.hpp"),
        "namespace scale {",
        "using certify::Iv;",
        excerpt(compare,"constexpr int V=64, K=4, N=193, B=44;","inline I up("),
        excerpt(scale,"constexpr int KM=32, VM=128, DM=128;","constexpr I BIG="),
        excerpt(scale,"inline bool shape(","// Phase 3B projection,"),
        excerpt(scale,"inline Iv scaled(","EXPORT int weight_batch"),
        excerpt(scale,"EXPORT int weight_row(","struct Triple {"),
        "}",
        "using scale::Q;",
        excerpt(compare,"inline I mag(","struct Iv {"),
        read("fast/columns.cpp").replace('#include "../scale/scale.cpp"',""),
        read("fast/propose.cpp").replace('#include "local.hpp"',"").replace('#include "gate.hpp"',header("fast/gate.hpp")),
        checks[:checks.index("inline void update(")]+"\n}",
        read("verification/sparse.cpp").replace('#include "scale.cpp"',"").replace('#include "gate.hpp"',header("verification/gate.hpp")),
        read("fast/interval.cpp"),
        read("fast/ids.cpp")
    ]
    result="\n".join(segments)
    require('#include "' not in result and "project_dim(" not in result and "EXPORT int weight_row(" in result,
            "non-standalone source")
    return result
