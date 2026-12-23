// Adapted for the checker from the audited Phase 3F.1 kernel. See TRUST.md.
// Independent fixed-width verifier for the archived model cohorts.
// Column projections are computed once. Only one additional dot product
// per pair is needed for the absolute column difference in the error bound.
// No sources of the proposal or of its original verifier are included.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>
#include <stdexcept>
#include <gmp.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using i64=int64_t;
using u64=uint64_t;
using big=__int128;
using ubig=__uint128_t;
using namespace std;
static constexpr i64 Q=i64(1)<<44;
static constexpr u64 S=u64(1)<<62;
static constexpr int L=20,V=128,D=32;
static void require(bool cond){if(!cond)throw logic_error("panel contract");}
static i64 absolute(i64 u){return u<0?-u:u;}
static i64 lower(big n,int radix){
    require(radix>=0&&radix<127);
    const big one=big(1)<<radix;
    big value=(n>=0?n>>radix:-((-n+one-1)>>radix));
    require(value>=-(big(1)<<55)&&value<=(big(1)<<55));
    return i64(value);
}
struct Integer{
    mpz_t z;
    Integer(){mpz_init(z);}
    ~Integer(){mpz_clear(z);}
    Integer(const Integer&)=delete;
    Integer& operator=(const Integer&)=delete;
    void parse(const char* value){
        require(mpz_set_str(z,value,10)==0&&mpz_sgn(z)>=0);
    }
    void set(ubig u){
        u64 limbs[2]={u64(u),u64(u>>64)};
        mpz_import(z,limbs[1]?2:1,-1,sizeof(u64),0,0,limbs);
    }
};
static i64 ceil_loss(big x,big y,const Integer* coeff,const Integer* bias,
                     int shift,Integer& tmp,Integer& out){
    require(x>=0&&y>=0&&shift>=0);
    tmp.set(ubig(x));mpz_mul(out.z,tmp.z,coeff[0].z);
    tmp.set(ubig(y));mpz_addmul(out.z,tmp.z,coeff[1].z);
    if(bias)mpz_add(out.z,out.z,bias->z);
    mpz_cdiv_q_2exp(out.z,out.z,shift);
    require(mpz_sizeinbase(out.z,2)<=45);
    u64 t=0;size_t nwords=0;
    mpz_export(&t,&nwords,-1,sizeof(t),0,0,out.z);
    require(nwords<=1&&t<=u64(Q));return i64(t);
}
struct Two{ i64 a,b; };
static big join(const i64* buf){
    return big(buf[1])*(big(1)<<64)+big(u64(buf[0]));
}
API int project(int k,int v,const i64* R,const i64* U,const i64* Vo,const i64* Z,
                const int* ex,const char** coeff,Two* p,Two* g){
    if(k<2||k>L||v<2||v>V)return -1;
    try{
        int rows=k*v;
        Integer cc[2*D+5],tmp,acc,constant;
        for(int i=0;i<2*D+5;i++)cc[i].parse(coeff[i]);
        vector<big> Z0(rows*D),A(v*v),Y(v*v),B(rows*v),T(rows*v);
        for(int i=0;i<rows*D;i++){
            Z0[i]=join(Z+i*2);
            big t=join(Vo+i*2);
            require(Z0[i]>=0&&-Z0[i]<=t&&t<=Z0[i]);
            for(int j=0;j<v;j++){
                i64 u=U[(i%D)*v+j];
                B[(i/D)*v+j]+=t*u;
                T[(i/D)*v+j]+=Z0[i]*absolute(u);
            }
        }
        for(int j=0;j<v;j++)for(int q=0;q<v;q++)for(int a=0;a<D;a++){
            big r=R[q*D+a];
            A[q*v+j]+=r*U[a*v+j];
            Y[q*v+j]+=(r<0?-r:r)*absolute(U[a*v+j]);
        }
        for(int m=0;m<v;m++)for(int j=0;j<m;j++){
            i64 delta[D];
            mpz_set(constant.z,cc[4].z);
            for(int i=0;i<D;i++){
                i64 x=U[i*v+m],y=U[i*v+j];
                delta[i]=absolute(x-y);
                tmp.set(ubig(delta[i]));mpz_addmul(constant.z,tmp.z,cc[5+i].z);
                tmp.set(ubig(absolute(x)+absolute(y)));mpz_addmul(constant.z,tmp.z,cc[5+D+i].z);
            }
            for(int q=0;q<v;q++){
                big x=0;
                for(int a=0;a<D;a++)x+=big(absolute(R[q*D+a]))*delta[a];
                big diff=A[q*v+m]-A[q*v+j];
                i64 c=ceil_loss(x,Y[q*v+m]+Y[q*v+j],cc,&constant,ex[2],tmp,acc);
                Two lr{lower(diff,ex[0])-c,lower(-diff,ex[0])-c};
                require(absolute(lr.a)<=129*Q&&absolute(lr.b)<=129*Q);
                p[(q*v+m)*v+j]=lr;
                p[(q*v+j)*v+m]={lr.b,lr.a};
            }
            for(int w=0;w<rows;w++){
                big x=0;
                for(int a=0;a<D;a++)x+=Z0[w*D+a]*delta[a];
                big diff=B[w*v+m]-B[w*v+j];
                i64 e=ceil_loss(x,T[w*v+m]+T[w*v+j],cc+2,nullptr,ex[3],tmp,acc);
                Two lr{lower(diff,ex[1])-e,lower(-diff,ex[1])-e};
                require(absolute(lr.a)<=129*Q&&absolute(lr.b)<=129*Q);
                g[(m*v+j)*rows+w]=lr;
                g[(j*v+m)*rows+w]={lr.b,lr.a};
            }
        }
        return 0;
    }catch(...){return -2;}
}

static u64 ceilgrid(ubig x,int bits){
    if(x==0)return 0;
    if(bits>=128)return 1;
    return u64(1+((x-1)>>bits));
}
static Two enclose(i64 s,i64 c,int p,const u64* grid){
    require(s<=c);
    ubig gap=ubig(big(c)-s);
    if(!gap)return {Q,Q};
    if(gap>=(ubig(64)<<p))return {0,1};
    int index=int((gap*32)>>p);
    u64 x=u64((gap<<(62-p))&(S/32-1));
    u64 lo=0,hi=S;
    for(int i=10;i;i--){
        ubig a=ubig(x)*lo,b=ubig(x)*hi;
        lo=S-(b?1+u64((b-1)>>62)/i:0);
        hi=S-u64(a>>62)/i;
    }
    const u64* line=grid+index*3;
    int shift=int(line[2])+18;
    i64 L0=shift>=128?0:i64((ubig(lo)*line[0])>>shift);
    i64 H0=i64(ceilgrid(ubig(hi)*line[1],shift));
    i64 e=i64(ceilgrid(gap<<20,p));
    i64 a=lower(big(L0)*(Q-e),44);
    i64 low=lower(big(a)*(Q-(Q>>24)),44)-1;
    i64 high=i64((big(H0)*(Q+(Q>>24))-1)/(Q-e))+2;
    return {max<i64>(0,low),min<i64>(Q,high)};
}
static i64 inject(i64 z,Two h){return lower(big(z)*(z<0?h.b:h.a),44);}
static Two shift(Two a,Two h){return {inject(a.a,h),inject(a.b,h)};}

using Line=array<i64,L>;
struct Row{
    i64 base;
    array<Line,V> item;
    unsigned active;
    int width;
    i64 target;
    // Support function of the cardinality polytope with the designated symbol
    // forced. A fixed optimum cutoff evaluates every possible distinguished slot.
    bool can(int n,const Line& best,const Line* distinguished)const{
        Line v=best;
        nth_element(v.begin(),v.begin()+n-1,v.begin()+width,greater<i64>());
        i64 lambda=v[n-1],total=base+lambda*n;
        i64 correction=-(i64(1)<<61);
        for(int t=0;t<width;t++){
            i64 cap=max(best[t],lambda);
            total+=cap-lambda;
            if(distinguished)correction=max(correction,(*distinguished)[t]-cap);
        }
        return total+(distinguished?correction:0)>=target;
    }
};
static constexpr i64 missing_value=-(i64(1)<<60);

static int verify_order(const Row& f,int m,int k,int v,int cap,const int16_t* proof,
                        unsigned* failures,u64* stats){
    for(int n=1;n<=cap;n++)if(f.active&(1u<<n)){
        const int16_t *slab=proof+n*v*7;
        for(int t=0;t<3;t++){
            Line best;best.fill(missing_value);
            for(int r=0;r<m;r++){
                int a=t==0?r:slab[r*7+1+2*t];
                if(a<0||a>=m)return -5;
                for(int i=0;i<k-1;i++)best[i]=max(best[i],f.item[a][i]);
                unsigned &cell=failures[t*v+r];
                if(!(cell&(1u<<n))&&f.can(n,best,&f.item[a])){
                    cell|=1u<<n;
                    stats[4]++;
                }
            }
        }
    }
    return 0;
}
static void mask(u64* out,ubig z){
    out[0]=u64(z);out[1]=u64(z>>64);
}
static void on_root(int k,int v,int q,int m,const Two* p,const Two* g,
                    const Two* dom,const Two* factors,const int16_t* proof,u64* out,u64* stats){
    const int w=k-1,cap=m?w-(q<m):0;
    vector<Row> negative;
    unsigned forced[V]{},seen=0,failures[3*V]{};
    bool no0=false;
    Row a{},b{};
    a.width=b.width=w;
    a.target=-15;b.target=16;
    for(int j=0;j<v;j++)if(j!=m){
        Two z=p[j];
        const Two* c=g+j*k*v;
        const Two last=shift(z,factors[w]);
        const int y=w*v+q;
        a.base=-inject(c[y].a+last.a,dom[y]);
        b.base=inject(c[y].b+last.b,dom[y]);
        Line worst[2];
        worst[0].fill(missing_value);
        worst[1].fill(missing_value);
        for(int i=0;i<w;i++){
            Two adj=shift(z,factors[i]);
            auto locate=[&](int t){
                int x=i*v+t;
                return Two{-inject(c[x].a+adj.a,dom[x]),inject(c[x].b+adj.b,dom[x])};
            };
            auto fix=locate(m);
            a.base+=fix.a;b.base+=fix.b;
            for(int t=0;t<m;t++){
                Two current=locate(t);
                a.item[t][i]=current.a-fix.a;
                b.item[t][i]=current.b-fix.b;
                worst[0][i]=max(worst[0][i],a.item[t][i]);
                worst[1][i]=max(worst[1][i],b.item[t][i]);
            }
        }
        no0=no0||(a.base>=a.target);
        if(b.base>=b.target)seen|=1u;
        if(!cap)continue;
        a.active=b.active=0;
        for(int n=1;n<=cap;n++){
            if(a.can(n,worst[0],nullptr))a.active|=1u<<n;
            if(b.can(n,worst[1],nullptr))b.active|=1u<<n;
        }
        if(a.active)require(verify_order(a,m,k,v,cap,proof,failures,stats)==0);
        if(!b.active)continue;
        seen|=b.active;
        for(int t=0;t<m;t++)for(int n=1;n<=cap;n++)
            if((b.active>>n&1)&&b.can(n,b.item[t],nullptr))forced[t]|=1u<<n;
        negative.push_back(b);
    }
    // Check all positive positions against the submitted rank witnesses.
    for(int j=0;j<3;j++)require(proof[2+2*j]==0 || (proof[2+2*j]==1 && !no0));
    for(int n=1;n<=cap;n++){
        for(int t=0;t<3;t++){
            ubig labels=0;
            for(int i=0;i<m;i++){
                int index=(n*v+i)*7+2*t;
                int x=t==0?i:proof[index+1];
                require(x>=0&&x<m&&!(labels&(ubig(1)<<x)));
                labels|=ubig(1)<<x;
                int blocked=(failures[t*v+i]>>n)&1;
                require(proof[index+2]==0 || (proof[index+2]==1 && !blocked));
                stats[1]++;
            }
        }
    }
    for(int n=0;n<=cap;n++){
        stats[0]++;
        u64* here=out+n*2*(v+1);
        mask(here+2*v,(seen>>n)&1u);
        if(!n||!(seen&(1u<<n)))continue;
        for(int i=0;i<m;i++){
            if((forced[i]>>n)&1){
                mask(here+2*i,ubig(1)<<i);
                stats[2]++;
                continue;
            }
            if(n==1)continue;
            ubig acc=0;
            for(int a0=0;a0<m;a0++)if((forced[a0]>>n)&1){
                for(auto& f:negative)if((f.active>>n)&1){
                    Line free{};
                    for(int z0=0;z0<w;z0++)free[z0]=max(f.item[a0][z0],f.item[i][z0]);
                    if(f.can(n,free,&f.item[i])){
                        // The all-i case was excluded by forced[i]. Both symbols occur.
                        acc|=ubig(1)<<a0;stats[3]++;break;
                    }
                }
            }
            mask(here+2*i,acc);
        }
    }
}
API int panel(int k,int v,int q,int exponent,const i64* scores,const u64* grid,
              const Two* factors,const Two* p,const Two* g,const int16_t* proof,u64* out,u64* stats){
    if(k<2||k>L||v<2||v>V||q<0||q>=v||exponent<5||exponent>58)return -1;
    try{
        i64 c=scores[(k-1)*v+q];
        vector<Two> thresholds(k*v);
        for(int m=0;m<v;m++){
            for(int i=0;i<k-1;i++)c=max(c,scores[i*v+m]);
            if(m<q)continue;
            for(int i=0;i<k;i++)for(int j=0;j<=(i==k-1?0:m);j++){
                int row=i*v+(i==k-1?q:j);
                thresholds[row]=enclose(scores[row],c,exponent,grid);
            }
            on_root(k,v,q,m,p+(q*v+m)*v,g+m*v*k*v,thresholds.data(),factors,
                    proof+m*k*v*7,out+m*k*(v+1)*2,stats);
        }
        return 0;
    }catch(...){return -2;}
}
