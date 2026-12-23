#pragma once
#include <cstdint>
#include <algorithm>
#include <numeric>
#include <vector>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
using I=int64_t;
using W=__int128;
using std::min;
using std::max;
namespace scale {constexpr I BIG=I(1)<<61;}
namespace certify {
struct Iv{I l,h;};
static_assert((W(-5)>>1)==-3);
inline I lower(I x,Iv w){return I((W(x)*(x<0?w.h:w.l))>>44);}
}
