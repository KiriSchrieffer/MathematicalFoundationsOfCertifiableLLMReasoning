// Diagnostic only. No inclusion of the implementation under examination.
#include <cstdint>
#include <cstring>
#include <mpfr.h>
#include <gmp.h>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

static void assign(mpfr_t x, mpz_t t, uint64_t n, int p) {
    mpz_import(t,1,-1,sizeof(n),0,0,&n);
    mpfr_set_z_2exp(x,t,-p,MPFR_RNDN);
}
EXPORT const char *rev() {return mpfr_get_version();}
EXPORT int grid_check(const uint64_t* grid,int count) {
    mpfr_t x,l,h,lim;
    mpz_t t;
    mpz_init(t);
    mpfr_inits2(512,x,l,h,lim,(mpfr_ptr)0);
    int bad=-1;
    for(int i=0;i<count;i++) {
        mpfr_set_si(x,-i,MPFR_RNDN);
        mpfr_div_2ui(x,x,5,MPFR_RNDN);
        mpfr_exp(l,x,MPFR_RNDD);
        mpfr_exp(h,x,MPFR_RNDU);
        assign(lim,t,grid[3*i],grid[3*i+2]);
        if(mpfr_cmp(l,lim)<0){bad=i;break;}
        assign(lim,t,grid[3*i+1],grid[3*i+2]);
        if(mpfr_cmp(h,lim)>0){bad=i;break;}
    }
    mpfr_clears(x,l,h,lim,(mpfr_ptr)0);
    mpz_clear(t);
    return bad;
}

EXPORT int reference(const uint64_t *gaps,int p,uint32_t* result,int count) {
    int bad=-1;
    mpfr_t x,l,h;
    mpz_t t;
    mpz_init(t);
    mpfr_inits2(96,x,l,h,(mpfr_ptr)0);
    for(int i=0;i<count;i++) {
        assign(x,t,gaps[i],p);
        float a=mpfr_get_flt(x,MPFR_RNDN);
        if(a>=150){result[i]=0;continue;}
        if(mpfr_set_flt(x,-a,MPFR_RNDN)!=0){bad=i;break;}
        bool hit=false;
        for(int bits=96;bits<=1536;bits*=2){
            mpfr_set_prec(l,bits);mpfr_set_prec(h,bits);
            mpfr_exp(l,x,MPFR_RNDD);
            mpfr_exp(h,x,MPFR_RNDU);
            float y=mpfr_get_flt(l,MPFR_RNDN),z=mpfr_get_flt(h,MPFR_RNDN);
            if(y==z){
                std::memcpy(&result[i],&y,4);
                hit=true;break;
            }
        }
        if(!hit){bad=i;break;}
    }
    mpfr_clears(x,l,h,(mpfr_ptr)0);
    mpz_clear(t);
    return bad;
}
