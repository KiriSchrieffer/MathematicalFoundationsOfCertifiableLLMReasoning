// Ordered front end and interval tail only. Does not compute complete logits.
#include <immintrin.h>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <cmath>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace slab {
constexpr int MAX_D=128,MAX_V=64,MAX_K=5;
static_assert(std::numeric_limits<float>::is_iec559&&sizeof(float)==4);
struct Mode {
    unsigned saved;
    Mode():saved(_mm_getcsr()){_mm_setcsr(0x1f80);}
    ~Mode(){_mm_setcsr(saved);}
    int code()const{
        unsigned x=_mm_getcsr();
        return ((x&0xffc0)!=0x1f80||(x&0x0d))?1:0;
    }
};
inline bool ok(int k,int v,int d){
    return k>=3&&k<=MAX_K&&v>=2&&v<=MAX_V&&d>=2&&d<=MAX_D;
}

inline void project(int d,const float* input,const float* matrix,float* out) {
    std::fill_n(out,d,0.f);
    for(int i=0;i<d;i++){
        float x=input[i];
        for(int j=0;j<d;j++)out[j]+=x*matrix[i*d+j];
    }
}

API int front_eval(int k,int v,int d,const float* E,const float* P,const float* Qmat,
                   const float* Kmat,const float* Vmat,float* residual,float* scores,float* value){
    if(!ok(k,v,d))return -1;
    Mode mode;
    alignas(32) float key[MAX_K*MAX_V*MAX_D],row[MAX_D],query[MAX_D];
    for(int s=0;s<k*v;s++){
        for(int h=0;h<d;h++)row[h]=E[(s%v)*d+h]+P[(s/v)*d+h];
        if(s/v==k-1)std::copy_n(row,d,residual+(s%v)*d);
        project(d,row,Kmat,key+s*d);
        project(d,row,Vmat,value+s*d);
    }
    float root=std::sqrt(float(d));
    for(int q=0;q<v;q++){
        project(d,residual+q*d,Qmat,query);
        for(int s=0;s<k*v;s++){
            float dot=0;
            for(int h=0;h<d;h++)dot+=query[h]*key[s*d+h];
            scores[q*k*v+s]=dot/root;
        }
    }
    return mode.code();
}

// h arrays in units of actual binary32 h. Endpoints already rounded RN-even
// by the trusted exponential routine. Masks were checked against each slice.
API int raw_last(int k,int v,int d,int q,uint64_t readout,const uint64_t* masks,
                 const float* h,const float* res,const float* value,const float* O,
                 const float* U,float* result) {
    if(!ok(k,v,d)||q<0||q>=v||!readout||(v<64&&readout>>v))return -1;
    Mode mode;
    float denom_l=0,denom_h=0;
    for(int i=0;i<k;i++){
        uint64_t choices=masks[i];
        if(!choices || (v<64&&choices>>v))return -2;
        float l=1.f,r=0;
        while(choices){
            int t=__builtin_ctzll(choices);choices&=choices-1;
            int p=(i*v+t)*2;
            if(!(0<=h[p]&&h[p]<=h[p+1]&&h[p+1]<=1))return -3;
            l=std::min(l,h[p]);r=std::max(r,h[p+1]);
        }
        denom_l+=l;denom_h+=r;
    }
    denom_l=std::max(1.f,denom_l);
    if(!(denom_l<=denom_h&&denom_h<=float(k)))return -4;
    alignas(32) float lo[MAX_D]{},hi[MAX_D]{},zl[MAX_D],zh[MAX_D],yl[MAX_D]{},yh[MAX_D]{};
    for(int i=0;i<k;i++){
        std::fill_n(zl,d,std::numeric_limits<float>::max());
        std::fill_n(zh,d,-std::numeric_limits<float>::max());
        for(uint64_t m=masks[i];m;){
            int t=__builtin_ctzll(m);m&=m-1;
            int slot=i*v+t;
            float a=h[slot*2]/denom_h,b=h[slot*2+1]/denom_l;
            for(int j=0;j<d;j++){
                float x=value[slot*d+j];
                float l=x*a,r=x*b;
                zl[j]=std::min(zl[j],std::min(l,r));zh[j]=std::max(zh[j],std::max(l,r));
            }
        }
        for(int j=0;j<d;j++){lo[j]+=zl[j];hi[j]+=zh[j];}
    }
    for(int i=0;i<d;i++){
        for(int j=0;j<d;j++){
            float x=O[i*d+j],l=x*lo[i],r=x*hi[i];
            yl[j]+=std::min(l,r);yh[j]+=std::max(l,r);
        }
    }
    for(int j=0;j<d;j++){yl[j]+=res[q*d+j];yh[j]+=res[q*d+j];}
    while(readout){
        int j=__builtin_ctzll(readout);readout&=readout-1;
        float a=0,b=0;
        for(int i=0;i<d;i++){
            float x=U[i*v+j],l=x*yl[i],r=x*yh[i];
            float low=std::min(l,r),high=std::max(l,r);
            if(i+1<d){a+=low;b+=high;}
            else{
                result[j*4]=a;
                result[j*4+1]=low;
                result[j*4+2]=b;
                result[j*4+3]=high;
            }
        }
    }
    return mode.code();
}
} // namespace slab
