// One call enumerates all ordered triples for a fixed final token. The Python
// caller checks the shapes, finite ranges and positive denominators beforehand.
#include <algorithm>
#include <cstdint>
#include <limits>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace {
constexpr double neg_inf = -std::numeric_limits<double>::infinity();

// The excluded class has already been replaced by -infinity in 'left'.
inline double max_other(const double* left, const double* right, int v) {
    int j = 0;
    double best = neg_inf;
#ifdef __AVX2__
    __m256d a = _mm256_set1_pd(neg_inf), b = a, c = a, d = a;
    for (; j + 16 <= v; j += 16) {
        auto sum = [&](int k) {
            return _mm256_add_pd(_mm256_loadu_pd(left + k), _mm256_loadu_pd(right + k));
        };
        a = _mm256_max_pd(a, sum(j));
        b = _mm256_max_pd(b, sum(j + 4));
        c = _mm256_max_pd(c, sum(j + 8));
        d = _mm256_max_pd(d, sum(j + 12));
    }
    double final4[4];
    _mm256_storeu_pd(final4, _mm256_max_pd(_mm256_max_pd(a, b), _mm256_max_pd(c, d)));
    best = *std::max_element(final4, final4 + 4);
#endif
    for (; j < v; ++j) best = std::max(best, left[j] + right[j]);
    return best;
}
}

extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
void enumerate4(int v, int q, const double* weights, const double* z,
                double* margins, uint8_t* preds, uint8_t* ties,
                int32_t* census, int32_t* bad) {
    double left[64];
    const int last = 3 * v + q;
    int index = 0;
    for (int a = 0; a < v; ++a) {
        for (int b = 0; b < v; ++b) {
            const double den0 = (weights[a] + weights[v + b]) + weights[last];
            for (int j = 0; j < v; ++j)
                left[j] = (z[a*v+j] + z[(v+b)*v+j]) + z[last*v+j];
            for (int c = 0; c < v; ++c, ++index) {
                const int m = std::max(std::max(a, b), std::max(c, q));
                const int n = (a < m) + (b < m) + (c < m);
                const int group = m * 4 + n;
                ++census[group];
                const double* right = z + (2*v+c)*v;
                const double save = left[m], target = save + right[m];
                left[m] = neg_inf;
                const double other = max_other(left, right, v);
                left[m] = save;
                margins[index] = (target - other) / (den0 + weights[2*v+c]);
                preds[index] = static_cast<uint8_t>(m);
                ties[index] = 0;
                if (target > other) continue;

                // Re-scan only non-strict outcomes for top ties and first argmax.
                int count = 0;
                for (int j = 0; j < v; ++j) {
                    if (left[j] + right[j] == other && count++ == 0)
                        preds[index] = static_cast<uint8_t>(j);
                }
                ties[index] = (count > 1);
                const int lower = std::max({a < m ? a : -1, b < m ? b : -1, c < m ? c : -1});
                bad[group] = std::max(bad[group], n == 0 ? v : m - lower);
            }
        }
    }
}
