// Phase 3E.2. Exact dyadic products, directed constants and proof tables.
// No native floating arithmetic in the bound-generating code.
#include <cstdint>
#include <climits>
#include <algorithm>
#include <gmp.h>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
namespace interval {
using i64=int64_t;
using u64=uint64_t;
using wide=__int128;
using uwide=unsigned __int128;
static_assert((-wide(5)>>1)==-3,"need arithmetic right shift");

inline int bits(u64 x){return x ? 64-__builtin_clzll(x) : 0;}
inline int bits128(uwide n){return n>>64 ? 64+bits(u64(n>>64)) : bits(u64(n));}

// x is a nonnegative absolute gap in units of 2^-p. Only after this step
// can the argument be fed to the real exponential.
inline u64 nearest_nonneg(u64 x, int shift) {
    if (shift<=0) return x;
    if (shift>64) return 0;
    if (shift==64) return x>(u64(1)<<63);
    u64 q=x>>shift, rem=x-(q<<shift), mid=u64(1)<<(shift-1);
    return q+(rem>mid || (rem==mid && (q&1)));
}

inline uint32_t encode(u64 x,int p) {
    if(!x) return 0;
    int shift=std::max({bits(x)-24,p-149,0});
    u64 m=nearest_nonneg(x,shift);
    int unit=shift-p;
    if(!m) return 0;
    while(m<(1u<<23) && unit>-149){m<<=1; --unit;}
    if(unit> -22 || unit < -149 || m>(1u<<24))return 0xffffffffu;
    return uint32_t(m+ (u64(unit+149)<<23));
}

constexpr int F=62;
constexpr u64 S=u64(1)<<F;
inline uint32_t exp_gap(u64 gap,int p,const u64* coeff) {
    // Input is exact (not rounded), nonnegative, <= INT64_MAX and p<=58.
    if(!gap)return 0x3f800000u;
    int sh=std::max(0,bits(gap)-24);
    u64 x=nearest_nonneg(gap,sh)<<sh;
    if(uwide(x)>=(uwide(150)<<p))return 0;
    u64 j=x>>(p-5);
    u64 y=(x-(j<<(p-5)))<<(F-p);
    u64 lo=0,hi=S;
    if(y) {
        for(int a=10;a>=1;--a){
            uwide lm=uwide(y)*hi, hm=uwide(y)*lo;
            u64 left=S-(lm ? u64(((lm-1)>>F)/a)+1 : 0);
            hi=S-u64((hm>>F)/a);
            lo=left;
        }
    } else lo=S;
    auto t=coeff+3*j;
    u64 l=u64((uwide(lo)*t[0])>>F);
    u64 r=u64((uwide(hi)*t[1]+S-1)>>F);
    uint32_t a=encode(l,int(t[2])),b=encode(r,int(t[2]));
    return a==b?a:0xffffffffu;  // unresolved goes to certified slow path
}
inline void weight(uint32_t code, i64& l,i64& r){
    if(!code){l=r=0;return;}
    u64 e=code>>23,m=(code&0x7fffffu)+(e?1u<<23:0u);
    int cut=int(std::max(e,u64(1)))-150+44;
    if(cut>=0) l=r=i64(m<<cut);
    else if(cut<=-25){l=0;r=1;}
    else{l=i64(m>>(-cut));r=l+u64((u64(l)<<(-cut))!=m);}
}
struct Z {
    mpz_t z;
    Z(){mpz_init(z);}
    Z(const Z&)=delete;
    ~Z(){mpz_clear(z);}
    operator mpz_ptr(){return z;}
    void set(uwide v) {
        const u64 parts[]={u64(v),u64(v>>64)};
        mpz_import(z,2,-1,8,0,0,parts);
    }
};
inline i64 ceil_product(uwide x,uwide y,mpz_srcptr a,mpz_srcptr b,mpz_srcptr bias,
                        int shift,Z& tmp,Z& sum) {
    tmp.set(x);
    mpz_mul(sum,tmp,a);
    tmp.set(y);
    mpz_addmul(sum,tmp,b);
    if(bias) mpz_add(sum,sum,bias);
    mpz_cdiv_q_2exp(sum,sum,shift);
    if(mpz_sgn(sum.z)<0 || mpz_sizeinbase(sum,2)>60)return -1;
    u64 out=0;
    mpz_export(&out,nullptr,-1,8,0,0,sum);
    return i64(out);
}
inline wide fromparts(const u64* t){
    uwide x=(uwide(t[1])<<64)+t[0];
    return t[2]? -wide(x):wide(x);
}
inline bool reasonable(i64 v){return v>=-(i64(128)<<44) && v<(i64(128)<<44);}
}
using namespace interval;

EXPORT int gap_batch(const u64* c,const u64* gaps,int p,uint32_t* result,int count){
    if(p<5 || p>58 || count<0)return -1;
    int missed=0;
    for(int i=0;i<count;i++){
        auto r=exp_gap(gaps[i],p,c);
        result[i]=r;
        if(r>0x3f800000u)++missed;
    }
    return missed;
}

EXPORT int make_exp(const u64* c,const i64* s,const i64* ordered,int p,int v,int n,
                    const i64* ranks,const uint8_t* mark,i64* dest,uint32_t* bits_out) {
    if(p<5 || p>58 || v<=0 || n<=0 || n>4096 || v>256)return -1;
    int missed=0;
    for(int q=0;q<v;q++){
        auto row=s+q*n;
        for(int pi=0;pi<n;pi++) {
            i64 peak=ordered[q*n+pi];
            for(int slot=0;slot<n;slot++){
                size_t off=(size_t(q)*n+pi)*n+slot;
                if(!mark[off])continue;
                if(ranks[q*n+slot]>pi || row[slot]>peak)return -2;
                u64 gap=u64(wide(peak)-row[slot]);
                uint32_t r=exp_gap(gap,p,c);
                bits_out[off]=r;
                if(r>0x3f800000u){++missed;continue;}
                weight(r,dest[off*4],dest[off*4+1]);
            }
        }
    }
    return missed;
}

// Exact projection of the Phase 3B coefficients. The driver chooses a power
// of two per tensor, checks every signed product and dot bound in advance,
// then restores all removed powers in the coefficient or final right shift.
EXPORT int project64(const i64* r,const i64* u,const u64* vo_parts,const u64* z_parts,
                     int rr,int ru,int ro,int den,const char** coeff,
                     i64* a,i64* b,i64* C,i64* E){
    constexpr int d=32,v=64,n=256;
    int sa=298-44-rr-ru,sb=447-44-ro-ru;
    if(sa<0 || sb<0 || sa>=127 || sb>=127 || den<1 || den>8192)return 1;
    Z co[71],tmp,sum,off;
    for(int k=0;k<71;k++) {
        if(mpz_set_str(co[k],coeff[k],16)!=0 || mpz_sgn(co[k].z)<0)return 2;
        int adjust=(k==1||k==2)?rr+ru:(k==5||k==6)?ro+ru:k>=7?ru:0;
        if(adjust)mpz_mul_2exp(co[k],co[k],adjust);
    }
    wide vo[n*d],z[n*d];
    for(int i=0;i<n*d;i++){
        vo[i]=fromparts(vo_parts+3*i);
        z[i]=fromparts(z_parts+3*i);
    }
    for(int m=0;m<v;m++)for(int j=m+1;j<v;j++){
        i64 del[d],abs_del[d],mass[d];
        mpz_set(off,co[3]);
        for(int k=0;k<d;++k) {
            i64 l=u[k*v+m],h=u[k*v+j];
            del[k]=l-h;
            abs_del[k]=del[k]<0?-del[k]:del[k];
            mass[k]=(l<0?-l:l)+(h<0?-h:h);
            tmp.set(abs_del[k]);mpz_addmul(off,tmp,co[7+k]);
            tmp.set(mass[k]);mpz_addmul(off,tmp,co[7+d+k]);
        }
        for(int q=0;q<v;q++){
            wide x=0,y=0,p=0;
            for(int k=0;k<d;++k) {
                wide t=r[q*d+k],at=t<0?-t:t;
                x+=at*abs_del[k]; y+=at*mass[k]; p+=t*del[k];
            }
            if(bits128(p<0?-p:p)>sa+52)return 3;
            int mj=(q*v+m)*v+j,jm=(q*v+j)*v+m;
            a[mj]=i64(p>>sa); a[jm]=i64((-p)>>sa);
            i64 loss=ceil_product(x,y,co[1],co[2],off,den,tmp,sum);
            if(!reasonable(a[mj])||!reasonable(a[jm])||loss<0||loss>(i64(1)<<44))return 4;
            C[mj]=C[jm]=loss;
        }
        for(int i=0;i<n;i++){
            wide x=0,y=0,p=0;
            for(int k=0;k<d;++k) {
                wide t=z[i*d+k];
                x+=t*abs_del[k]; y+=t*mass[k]; p+=vo[i*d+k]*del[k];
            }
            if(bits128(p<0?-p:p)>sb+52)return 5;
            int mj=(m*n+i)*v+j,jm=(j*n+i)*v+m;
            b[mj]=i64(p>>sb);b[jm]=i64((-p)>>sb);
            i64 loss=ceil_product(x,y,co[5],co[6],nullptr,den,tmp,sum);
            if(!reasonable(b[mj])||!reasonable(b[jm])||loss<0||loss>(i64(1)<<44))return 6;
            E[mj]=E[jm]=loss;
        }
    }
    return 0;
}

#include "../phase3d2/windows.cpp"

// For one fixed q,m,pivot the exact table lower bound of a reverse
// comparison is also an upper witness for the original comparison.
EXPORT int coefficients_on_slots(const I** t, int count, const I* index, const uint8_t* ready,
                                  I* fourth,I* signal,I* reverse){
    Data d(t);
    for(int row=0;row<count;row++){
        I q=index[4*row],m=index[4*row+1],p=index[4*row+2],slot=index[4*row+3];
        if(q<0||q>=V||m<q||m>=V||p<0||p>=N||slot<0||slot>=K*V)return -1;
        I i=slot/V,id=(q*N+p)*N+(i==3 ? N-1 : slot);
        if((i==3 && slot%V!=q)||ready[id]!=2)return -2;
        Iv h={d.bounds[4*id],d.bounds[4*id+1]};
        Iv di={d.delta[2*i],d.delta[2*i+1]};
        for(int j=0;j<V;j++){
            I ai=(q*V+m)*V+j,bi=(m*K*V+slot)*V+j;
            I ar=(q*V+j)*V+m,br=(j*K*V+slot)*V+m;
            fourth[row*V+j]=lower(lower(d.a[ai]-d.C[ai],di)+d.b[bi]-d.E[bi],h);
            signal[row*V+j]=lower(lower(d.a[ai],di)+d.b[bi],h);
            reverse[row*V+j]=lower(lower(d.a[ar]-d.C[ar],di)+d.b[br]-d.E[br],h);
        }
    }
    return 0;
}
