// Exhaustive F0 for K=4 or 5, V=64, d=32. Each state computes every logit.
// The graph uses FP32 mul and add separately in the order of the source axis.
// No label, geometric mask or prior output is read in this translation unit.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>
#include <immintrin.h>
#include <mpfr.h>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
#if defined(__FAST_MATH__) || defined(__FMA__)
#error "no fast-math or fused instructions"
#endif

namespace {
using u64 = std::uint64_t;
using u32 = std::uint32_t;
constexpr int V=64, D=32;
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float)==4);
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double)==8);

struct Round {
    const unsigned saved;
    Round():saved(_mm_getcsr()) { _mm_setcsr(0x1f80); }
    ~Round() { _mm_setcsr(saved); }
    int status() const {
        unsigned flags = _mm_getcsr();
        return ((flags & 0xffc0) != 0x1f80 || (flags & 0x0d)) ? 1 : 0;
    }
};

// Independent directed MPFR fallback and the reference for auditing our table.
struct Exponential {
    mpfr_t input, low, high;
    double grid[150*64];
    u64 fallback = 0;
    Exponential() {
        mpfr_inits2(80,input,low,high,(mpfr_ptr)0);
        double whole[150], part[64];
        for(int i=0;i<150;++i) {
            mpfr_set_si(input,-i,MPFR_RNDN);
            mpfr_exp(low,input,MPFR_RNDN);
            whole[i]=mpfr_get_d(low,MPFR_RNDN);
        }
        for(int i=0;i<64;++i) {
            mpfr_set_si_2exp(input,-i,-6,MPFR_RNDN);
            mpfr_exp(low,input,MPFR_RNDN);
            part[i]=mpfr_get_d(low,MPFR_RNDN);
        }
        for(int i=0;i<150*64;++i) grid[i]=whole[i>>6]*part[i&63];
    }
    ~Exponential() { mpfr_clears(input,low,high,(mpfr_ptr)0); }
    float reference(float delta) {
        if(delta == 0) return 1.0f;
        if(delta <= -150) return 0.0f;
        ++fallback;
        if(mpfr_set_flt(input,delta,MPFR_RNDN)!=0) return -2;
        for(int bits=80;bits<=1280;bits*=2) {
            mpfr_set_prec(low,bits);
            mpfr_set_prec(high,bits);
            mpfr_exp(low,input,MPFR_RNDD);
            mpfr_exp(high,input,MPFR_RNDU);
            float l=mpfr_get_flt(low,MPFR_RNDN), r=mpfr_get_flt(high,MPFR_RNDN);
            if(l==r) return l;
        }
        return -2;
    }
    inline float fast(float delta) {
        if(delta==0.0f) return 1.0f;
        if(delta<=-150.0f) return 0.0f;
        const double x=-double(delta);
        const unsigned idx=unsigned(x*64);
        const double rem=x-idx*(1.0/64);
        double z=1.0;
        #pragma GCC unroll 8
        for(int i=8;i>0;--i) z=1.0-(rem*(1.0/double(i)))*z;
        z*=grid[idx];
        // Absolute Taylor error <= (1/64)^9/9!. RN64 analysis in GRAPH.md.
        const float l=float(z*(1.0-0x1p-44));
        const float r=float(z*(1.0+0x1p-44));
        return l==r ? l : reference(delta);
    }
};

template<int B, int C, int F>
inline void project(const float *in, const float *matrix, float *out) {
    static_assert(C%(8*F)==0);
    for(int t=0;t<C;t+=8*F) {
        __m256 acc[B][F];
        #pragma GCC unroll 4
        for(int b=0;b<B;b++) {
            #pragma GCC unroll 8
            for(int j=0;j<F;j++) acc[b][j]=_mm256_setzero_ps();
        }
        for(int i=0;i<D;++i) {
            __m256 coeff[F];
            #pragma GCC unroll 8
            for(int j=0;j<F;j++) coeff[j]=_mm256_loadu_ps(matrix+i*C+t+8*j);
            #pragma GCC unroll 4
            for(int b=0;b<B;b++) {
                const __m256 x=_mm256_set1_ps(in[b*D+i]);
                #pragma GCC unroll 8
                for(int j=0;j<F;j++) acc[b][j]=_mm256_add_ps(acc[b][j],_mm256_mul_ps(x,coeff[j]));
            }
        }
        #pragma GCC unroll 4
        for(int b=0;b<B;b++) {
            #pragma GCC unroll 8
            for(int j=0;j<F;j++) _mm256_storeu_ps(out+b*C+t+8*j,acc[b][j]);
        }
    }
}

inline float reduce_max(__m256 v) {
    __m128 t = _mm_max_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    t = _mm_max_ps(t,_mm_movehl_ps(t,t));
    t = _mm_max_ss(t,_mm_shuffle_ps(t,t,_MM_SHUFFLE(1,1,1,1)));
    return _mm_cvtss_f32(t);
}

template<bool Low>
inline void classify(float *logits,int target,u64 *bad,u64 *near,u64 bit,u64 &ties) {
    const float selected=logits[target];
    logits[target]=-std::numeric_limits<float>::infinity();
    const __m256 a=_mm256_max_ps(_mm256_load_ps(logits),_mm256_load_ps(logits+8));
    const __m256 b=_mm256_max_ps(_mm256_load_ps(logits+16),_mm256_load_ps(logits+24));
    const __m256 c=_mm256_max_ps(_mm256_load_ps(logits+32),_mm256_load_ps(logits+40));
    const __m256 d=_mm256_max_ps(_mm256_load_ps(logits+48),_mm256_load_ps(logits+56));
    const __m256 best=_mm256_max_ps(_mm256_max_ps(a,b),_mm256_max_ps(c,d));
    const __m256 wanted=_mm256_set1_ps(selected);
    if(_mm256_movemask_ps(_mm256_cmp_ps(best,wanted,_CMP_GE_OQ))) {
        *bad |= bit;
        if(!_mm256_movemask_ps(_mm256_cmp_ps(best,wanted,_CMP_GT_OQ))) ++ties;
    } else if constexpr(Low) {
        // Phase 3E's greatest binary64 value at most 1/100.
        if(double(selected)-double(reduce_max(best)) <= 0x1.47ae147ae147ap-7) *near |= bit;
    }
}

template<int K,int B,int F,int G,bool Low>
int execute(int q0,int q1,int pos,int count,const float *res,const float *scores,const float *val,
            const float *exp,const float *O,const float *U,u64 *bad,u64 *near,u64 *ties,float *save) {
    constexpr int N=(K-1)*V+1;
    constexpr int anchor=N-1;
    u64 equal=0;
    for(int q=q0;q<q1;++q) {
        const u64 bit=u64(1)<<q;
        const float *s=scores+q*K*V;
        const float *weights=exp+q*N*N;
        const int last=anchor+q;
        for(int start=pos;start<pos+count;start+=V) {
            int common=anchor, top=q;
            float maximum=s[last];
            int option[K];
            option[K-1]=last;
            #pragma GCC unroll 4
            for(int i=0;i<K-2;i++) {
                const int t=(start>>(6*(K-2-i)))&63;
                const int a=i*V+t;
                option[i]=a;
                top=std::max(top,t);
                if(s[a]>maximum){maximum=s[a];common=a;}
            }
            for(int off=0;off<V;off+=B) {
                alignas(32) float z[B*D],y[B*D],logits[B*V];
                int targets[B];
                #pragma GCC unroll 4
                for(int b=0;b<B;b++) {
                    const int token=off+b;
                    const int t=(K-2)*V+token;
                    option[K-2]=t;
                    targets[b]=std::max(top,token);
                    const float *row=weights+N*(s[t]>maximum ? t : common);
                    float numerator[K],den=0.0f;
                    #pragma GCC unroll 5
                    for(int i=0;i<K;i++) {
                        numerator[i]=row[i==K-1 ? anchor : option[i]];
                        den+=numerator[i];
                    }
                    if(!(den>=1.0f && den<=float(K))) return 8;
                    __m256 a[4]={};
                    #pragma GCC unroll 5
                    for(int i=0;i<K;i++) {
                        const __m256 p=_mm256_set1_ps(numerator[i]/den);
                        const float *v=val+D*option[i];
                        #pragma GCC unroll 4
                        for(int d=0;d<4;d++)
                            a[d]=_mm256_add_ps(a[d],_mm256_mul_ps(_mm256_loadu_ps(v+8*d),p));
                    }
                    #pragma GCC unroll 4
                    for(int d=0;d<4;d++) _mm256_store_ps(z+b*D+8*d,a[d]);
                }
                project<B,D,F>(z,O,y);
                for(int i=0;i<B*D;i+=8)
                    _mm256_store_ps(y+i,_mm256_add_ps(_mm256_load_ps(y+i),_mm256_loadu_ps(res+q*D+(i%D))));
                project<B,V,G>(y,U,logits);
                if(save) std::memcpy(save+(start-pos+off)*V,logits,sizeof(logits));
                #pragma GCC unroll 4
                for(int b=0;b<B;b++) {
                    int idx=start+off+b;
                    classify<Low>(logits+b*V,targets[b],bad+idx,Low?near+idx:nullptr,bit,equal);
                }
            }
        }
    }
    *ties=equal;
    return 0;
}
}

API const char *version() { return mpfr_get_version(); }

API int prepare(int k,const float *E,const float *P,const float *Q,const float *Key,
                const float *Value,float *res,float *scores,float *val) {
    if(k!=4 && k!=5) return 2;
    Round mode;
    float keys[5*V*D];
    for(int slot=0;slot<k*V;slot++) {
        float input[D];
        for(int d=0;d<D;d++) input[d]=E[(slot%V)*D+d]+P[(slot/V)*D+d];
        if(slot>=(k-1)*V) std::memcpy(res+(slot%V)*D,input,sizeof(input));
        project<1,D,4>(input,Key,keys+slot*D);
        project<1,D,4>(input,Value,val+slot*D);
    }
    const float scale=std::sqrt(float(D));
    for(int q=0;q<V;q++) {
        float query[D];
        project<1,D,4>(res+q*D,Q,query);
        for(int t=0;t<k*V;t++) {
            float acc=0;
            for(int d=0;d<D;d++) acc=acc+query[d]*keys[t*D+d];
            scores[q*k*V+t]=acc/scale;
        }
    }
    return mode.status();
}

API int lookup(int k,const float *scores,float *out,u64 *counts,int reference) {
    if(k!=4 && k!=5)return 2;
    Round mode;
    Exponential fn;
    int N=(k-1)*V+1;
    u64 used=0;
    for(int q=0;q<V;q++) {
        const float* s=scores+q*k*V;
        for(int m=0;m<N;m++) {
            const float last=s[N-1+q];
            const float pivot=m==N-1 ? last : s[m];
            for(int t=0;t<N;t++) {
                const float current=t==N-1 ? last : s[t];
                float h=-1.0f;
                if(current<=pivot && pivot>=last) {
                    const float delta=current-pivot;
                    if(!std::isfinite(delta)) return 3;
                    h=reference ? fn.reference(delta) : fn.fast(delta);
                    if(!(h>=0 && h<=1)) return 4;
                    used++;
                }
                out[(q*N+m)*N+t]=h;
            }
        }
    }
    counts[0]=used;
    counts[1]=fn.fallback;
    return mode.status();
}

API int exp_test(int size,const float *in,float *out,int ref) {
    if(size<0) return 2;
    Round mode;
    Exponential fn;
    for(int i=0;i<size;i++) {
        if(!std::isfinite(in[i]) || in[i]>0) return 3;
        out[i]=ref ? fn.reference(in[i]) : fn.fast(in[i]);
        if(!(out[i]>=0 && out[i]<=1)) return 4;
    }
    return mode.status();
}

API int full_scan(int k,int variant,int low,int q0,int q1,int first,int count,
                  const float *r,const float *s,const float *v,const float *exp,
                  const float *O,const float *U,u64 *bad,u64 *near,u64 *ties,float *probe) {
    if((k!=4 && k!=5) || q0<0 || q0>=q1 || q1>64 || first<0 || count<=0 ||
       (first&63) || (count&63) || u64(first)+count>(u64(1)<<(6*(k-1))) ||
       (probe && q1-q0!=1) || (low!=0 && low!=1)) return 7;
    Round mode;
    int ret=9;
#define RUN(K,B,F,G,L) execute<K,B,F,G,L>(q0,q1,first,count,r,s,v,exp,O,U,bad,near,ties,probe)
#define CALL(K,B,F,G) ret=low ? RUN(K,B,F,G,true) : RUN(K,B,F,G,false)
#define DISPATCH(K) switch(variant) {case 0: CALL(K,1,4,8); break; case 1: CALL(K,2,4,4); break; \
                         case 2: CALL(K,4,2,2); break; case 3: CALL(K,2,4,8); break; default: return 9;}
    if(k==4) { DISPATCH(4) } else { DISPATCH(5) }
    return ret ? ret : mode.status();
}

API u64 population(const u64 *masks,int n) {
    u64 count=0;
    for(int i=0;i<n;i++) count+=__builtin_popcountll(masks[i]);
    return count;
}

API u64 unpack_ids(const u64 *masks,int n,u32 *out,u64 capacity) {
    u64 pos=0;
    for(int i=0;i<n;i++) {
        u64 x=masks[i];
        while(x) {
            if(pos>=capacity) return ~u64(0);
            out[pos++]=(u32(i)<<6) | u32(__builtin_ctzll(x));
            x &= x-1;
        }
    }
    return pos;
}
