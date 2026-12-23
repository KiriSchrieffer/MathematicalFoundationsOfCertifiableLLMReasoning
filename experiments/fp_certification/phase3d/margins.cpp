// F0 diagnostic only. Reuse Phase 3C's MPFR tables, FP environment, AVX2
// projections and single-example reference scan. No certificate is consulted.
#include "../phase3c/exhaustive.cpp"

static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);

API int margins(int q, const float *r, const float *scores, const float *values,
                const float *exp_lut, const float *O, const float *U, double *out) {
    if (q < 0 || q >= V) return 4;
    Rounding mode;
    const float *s = scores + q*K*V;
    for (int id = 0; id < V*V*V; ++id) {
        const int slots[K] = {id/(V*V), V+(id/V)%V, 2*V+id%V, 3*V+q};
        int peak = 3*V, target = q;
        float maximum = s[3*V+q];
        for (int i = 0; i < 3; ++i) {
            const int a = slots[i];
            if (s[a] > maximum) { maximum = s[a]; peak = a; }
            if (a%V > target) target = a%V;
        }
        const float *table = exp_lut + (q*N+peak)*N;
        float h[K], den = 0;
        for (int i = 0; i < K; ++i) {
            h[i] = table[i == 3 ? 3*V : slots[i]];
            if (!(h[i] >= 0 && h[i] <= 1)) return 5;
            den += h[i];
        }
        if (!(den >= 1 && den <= 4)) return 6;
        float z[D] = {}, y[D], logits[V];
        for (int i = 0; i < K; ++i) {
            const __m256 weight = _mm256_set1_ps(h[i]/den);
            for (int j = 0; j < D; j += 8) {
                const __m256 value = _mm256_loadu_ps(values + slots[i]*D + j);
                _mm256_storeu_ps(z+j, _mm256_add_ps(_mm256_loadu_ps(z+j),
                                                      _mm256_mul_ps(weight, value)));
            }
        }
        project<D,D>(z, O, y);
        for (int j = 0; j < D; ++j) y[j] += r[q*D+j];
        project<D,V>(y, U, logits);

        float rival = logits[target == 0 ? 1 : 0];
        for (int j = 0; j < V; ++j)
            if (j != target && logits[j] > rival) rival = logits[j];
        // FastTwoSum of target and -rival. Refuse if binary64 would lose a bit.
        // The magnitudes of finite binary32 terms and nonzero differences are
        // well within the normal range of binary64.
        double a = double(logits[target]), b = -double(rival);
        if (std::fabs(a) < std::fabs(b)) { const double t = a; a = b; b = t; }
        const double sum = a+b;
        if (!std::isfinite(sum) || b != sum-a) return 7;
        out[id] = sum;
    }
    return mode.status();
}
