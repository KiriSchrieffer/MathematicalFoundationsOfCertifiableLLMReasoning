// Read the two internal per-target masks. Neither result is passed to the oracle.
#include "../../fast/local.hpp"
#include "../../fast/gate.hpp"
#include "../scale.cpp"
#include "../gate.hpp"

EXPORT int gate_masks(int k, int v, int q, const int64_t **parts,
                      const int64_t *weights, uint64_t *result) {
    if(k<3 || k>5 || v<2 || v>64 || q<0 || q>=v) return -1;
    result[0] = certify::gate(k,v,q,parts,weights);
    result[1] = sparse_check::gate(k,v,q,parts,weights);
    return 0;
}
