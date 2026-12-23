// Adapted for the checker from the audited Phase 3F.1 kernel. See TRUST.md.
// A separate dense reference for the stated CPU graph. No sources from 3B--3F.
// gcc -fno-fast-math -ffp-contract=off. Matrix rows accumulated in order,
// vectorisation may occur only across independent output coordinates.
#include <algorithm>
#include <climits>
#include <cfloat>
#include <cmath>
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>
#include <mpfr.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using std::vector;
using std::map;
using std::size_t;
static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"IEEE binary32");
static_assert(std::numeric_limits<float>::digits==24&&FLT_RADIX==2,"precision");
static bool environment(){
    volatile float one=1.0f, half=0x1p-24f, minNorm=0x1p-126f,
                  bottom=0x1p-149f, down=0.5f, up=1.5f;
    return std::fegetround()==FE_TONEAREST&&one+half==one&&minNorm*down==0x1p-127f&&
           bottom*down==0&&bottom*up==0x1p-148f&&bottom+bottom==0x1p-148f;
}
static float special(float x,bool square){
    if(!square&&x<=-128.0f)return 0;
    if(!std::isfinite(x)||(!square&&x>0))throw std::overflow_error("special");
    // Get two real enclosures rounded back to binary32. No reliance on expf.
    for(int p=92;p<=736;p*=2){
        mpfr_t a,b,c;
        mpfr_inits2(p,a,b,c,(mpfr_ptr)0);
        mpfr_set_flt(a,x,MPFR_RNDN);
        if(square){mpfr_sqrt(b,a,MPFR_RNDD);mpfr_sqrt(c,a,MPFR_RNDU);}
        else{mpfr_exp(b,a,MPFR_RNDD);mpfr_exp(c,a,MPFR_RNDU);}
        float left=mpfr_get_flt(b,MPFR_RNDN),right=mpfr_get_flt(c,MPFR_RNDN);
        mpfr_clears(a,b,c,(mpfr_ptr)0);
        if(left==right)return left;
    }
    throw std::overflow_error("inconclusive rounding");
}
static void mat(int height,int width,const float* x,const float* M,float *dst){
    std::fill(dst,dst+width,0.0f);
    for(int i=0;i<height;i++){
        float a=x[i];
        const float* row=M+size_t(i)*width;
        for(int j=0;j<width;j++)dst[j]=dst[j]+a*row[j];
    }
}
struct Ref{
    int k,v,d;
    const float *E,*P,*Q,*K,*V,*O,*U;
    Ref(int k_,int v_,int d_,const float* ptr):k(k_),v(v_),d(d_){
        E=ptr;P=E+v*d;Q=P+k*d;K=Q+d*d;V=K+d*d;O=V+d*d;U=O+d*d;
    }
};
API int version(){return MPFR_VERSION_MAJOR*10000+MPFR_VERSION_MINOR*100+MPFR_VERSION_PATCHLEVEL;}
API int front(int k,int v,int d,const float* W,int q,float* resid,float* values,float* scores){
    if(k<2||k>32||v<2||v>128||d<1||d>128||q<0||q>=v||!environment())return -1;
    try{
        Ref r(k,v,d,W);
        vector<float> row(d),key(d),query(d);
        for(int i=0;i<d;i++)resid[i]=r.E[q*d+i]+r.P[(k-1)*d+i];
        mat(d,d,resid,r.Q,query.data());
        float root=special(float(d),true);
        for(int pos=0;pos<k;pos++)for(int t=0;t<v;t++){
            for(int h=0;h<d;h++)row[h]=r.E[t*d+h]+r.P[pos*d+h];
            mat(d,d,row.data(),r.K,key.data());
            mat(d,d,row.data(),r.V,values+(pos*v+t)*d);
            float score=0;
            for(int j=0;j<d;j++)score=score+query[j]*key[j];
            scores[pos*v+t]=score/root;
            if(!std::isfinite(scores[pos*v+t]))return -2;
        }
        return 0;
    }catch(...){return -3;}
}
API int infer(int k,int v,int d,const float *weights,int q,int count,const uint8_t* x,
              const float* resid,const float* values,const float* scores,
              float* logits){
    if(k<2||k>32||v<2||v>128||d<1||d>128||q<0||q>=v||count<1||count>100000||!environment())return -1;
    try{
        Ref f(k,v,d,weights);
        vector<float> h(k),z(d),o(d);
        map<float,float> expo;
        for(int j=0;j<count;j++){
            const uint8_t* seq=x+k*j;
            if(seq[k-1]!=q)return -2;
            float peak=-std::numeric_limits<float>::infinity();
            for(int i=0;i<k;i++){
                if(seq[i]>=v)return -3;
                float a=scores[i*v+seq[i]];
                if(!std::isfinite(a))return -4;
                peak=std::max(peak,a);
            }
            float den=0;
            for(int i=0;i<k;i++){
                float a=scores[i*v+seq[i]]-peak;
                auto at=expo.find(a);
                if(at==expo.end())at=expo.emplace(a,special(a,false)).first;
                h[i]=at->second;
                den=den+h[i];
            }
            if(!(den>=1&&den<=k))return -5;
            std::fill(z.begin(),z.end(),0);
            for(int i=0;i<k;i++){
                float w=h[i]/den;
                const float* t=values+(i*v+seq[i])*d;
                for(int a=0;a<d;a++)z[a]=z[a]+w*t[a];
            }
            mat(d,d,z.data(),f.O,o.data());
            for(int a=0;a<d;a++)o[a]=o[a]+resid[a];
            mat(d,v,o.data(),f.U,logits+v*j);
        }
        return 0;
    }catch(...){return -6;}
}
// Sum in reverse sequence order as exact integers. Also check that the
// alternative reverse direction is indexed by the same rival and root.
API int signs(int k,int v,int m,int count,const uint8_t* x,const int64_t* paired,
              const float* logits,int8_t *result){
    if(k<2||k>32||v<2||v>128||m<0||m>=v||count<=0||count>100000)return -1;
    for(int w=0;w<count;w++){
        bool f=true,b=false;
        int64_t pos[128]={},neg[128]={};
        for(int i=k-1;i>=0;i--){
            int t=x[w*k+i];
            if(t>m)return -2;
            auto p=paired+2*v*(i*v+t);
            for(int j=0;j<v;j++){
                pos[j]+=p[j];
                neg[j]+=p[j+v];
            }
        }
        const float* y=logits+w*v;
        for(int j=0;j<v;j++)if(j!=m){
            bool a=pos[j]>=16,c=neg[j]>=16;
            if((a&&!(y[m]>y[j]))||(c&&!(y[m]<y[j])))return -3;
            f=f&&a;b=b||c;
        }
        result[w]=int(f)-int(b);
    }
    return 0;
}
