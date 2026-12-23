// Independent hardware F0 for Gross 4-64-32. AVX2 spans output coordinates
// only. Every multiply rounds before the next add, in increasing input order.
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <immintrin.h>
#include <limits>
#include <mpfr.h>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
constexpr int D = 32, V = 64, K = 4, N = 3*V+1;

struct Rounding {
    unsigned saved = _mm_getcsr();
    Rounding() { _mm_setcsr(0x1f80); }  // RN-even, DAZ=FTZ=0, clear status
    ~Rounding() { _mm_setcsr(saved); }
    int status() const {
        const unsigned flags = _mm_getcsr();
        return ((flags & 0xffc0) != 0x1f80 || (flags & 0x0d)) ? 1 : 0;
    }
};

template<int Rows, int Cols>
inline void project(const float *row, const float *matrix, float *result) {
    __m256 acc[Cols/8];
    for (auto &v : acc) v = _mm256_setzero_ps();
    for (int i = 0; i < Rows; ++i) {
        const __m256 x = _mm256_set1_ps(row[i]);
        for (int j = 0; j < Cols/8; ++j) {
            const __m256 p = _mm256_mul_ps(x, _mm256_loadu_ps(matrix+i*Cols+8*j));
            acc[j] = _mm256_add_ps(acc[j], p);
        }
    }
    for (int j = 0; j < Cols/8; ++j) _mm256_storeu_ps(result+8*j, acc[j]);
}
}

API const char *version() { return mpfr_get_version(); }

API int prepare(const float *E, const float *P, const float *Q, const float *Key,
                const float *Value, float *r, float *scores, float *values, float *shifts) {
    Rounding mode;
    float key[K*V][D];
    for (int a = 0; a < K*V; ++a) {
        float row[D];
        for (int j = 0; j < D; ++j) row[j] = E[a%V*D+j] + P[a/V*D+j];
        project<D,D>(row, Key, key[a]);
        project<D,D>(row, Value, values+a*D);
        if (a >= 3*V) for (int j = 0; j < D; ++j) r[(a-3*V)*D+j] = row[j];
    }
    const float scale = std::sqrt(float(D));
    for (int q = 0; q < V; ++q) {
        float query[D];
        project<D,D>(r+q*D, Q, query);
        float *s = scores+q*K*V;
        for (int a = 0; a < K*V; ++a) {
            float sum = 0;
            for (int j = 0; j < D; ++j) sum += query[j]*key[a][j];
            s[a] = sum/scale;
        }
        // For fixed q only 193 local keys are possible. The last key is q.
        const float last = s[3*V+q];
        for (int m = 0; m < N; ++m) {
            const float peak = m == 3*V ? last : s[m];
            for (int t = 0; t < N; ++t) {
                const float slot = t == 3*V ? last : s[t];
                shifts[(q*N+m)*N+t] = peak >= last && slot <= peak ? slot-peak : 1.f;
            }
        }
    }
    return mode.status();
}

// Input shifts are finite binary32 values. A positive value is an unreachable
// entry and becomes a negative sentinel. A missed entry aborts the whole scan.
API int exponents(int count, const float *shift, float *out) {
    Rounding mode;
    mpfr_t x, lo, hi;
    mpfr_inits2(80, x, lo, hi, (mpfr_ptr)0);
    int status = 0;
    for (int i = 0; i < count; ++i) {
        if (shift[i] > 0) { out[i] = -1; continue; }
        if (shift[i] == 0) { out[i] = 1; continue; }
        if (shift[i] <= -150) { out[i] = 0; continue; }
        if (mpfr_set_flt(x, shift[i], MPFR_RNDN) != 0) { status = 2; break; }
        bool decided = false;
        for (int bits : {80, 160, 320, 640, 1280}) {
            mpfr_set_prec(lo, bits);
            mpfr_set_prec(hi, bits);
            mpfr_exp(lo, x, MPFR_RNDD);
            mpfr_exp(hi, x, MPFR_RNDU);
            const float lower = mpfr_get_flt(lo, MPFR_RNDN);
            const float upper = mpfr_get_flt(hi, MPFR_RNDN);
            if (lower == upper) { out[i] = lower; decided = true; break; }
        }
        if (!decided) { status = 3; break; }
    }
    mpfr_clears(x, lo, hi, (mpfr_ptr)0);
    return status ? status : mode.status();
}

API int scan(int q, int start, int count, const float *r, const float *scores,
             const float *values, const float *exp_lut, const float *O,
             const float *U, uint8_t *out, float *single) {
    if (q < 0 || q >= V || start < 0 || start >= V*V*V ||
        count <= 0 || count > V*V*V-start) return 4;
    Rounding mode;
    const float *s = scores + q*K*V;
    for (int n = 0; n < count; ++n) {
        const int id = start+n;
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
        if (count == 1) for (int j = 0; j < V; ++j) single[j] = logits[j];
        int pred = 0;
        bool tie = false;
        for (int j = 1; j < V; ++j) {
            if (logits[j] > logits[pred]) { pred = j; tie = false; }
            else if (logits[j] == logits[pred]) tie = true;
        }
        out[n] = uint8_t((pred != target) | (int(tie) << 1));
    }
    return mode.status();
}
