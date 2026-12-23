// Variable shapes. Only bounded integer arithmetic in the certification path.
#include "../native.cpp"
#include <numeric>
#include <cstdlib>

namespace scale {
constexpr int KM=32, VM=128, DM=128;
constexpr I BIG=I(1)<<61;
inline bool shape(int k,int v){return k>=2 && k<=KM && v>=2 && v<=VM;}

// Phase 3B projection, same lattice and sign as the 4-64 kernel. The caller
// proves 2*d*max(input)*max(U)<2^126 and the individual packing bounds.
EXPORT int project_dim(int k,int v,int d,const I* r,const I* u,const u64* vo_p,const u64* z_p,
                       int rr,int ru,int ro,int den,const char** coeff,I* a,I* b,I* ca,I* eb) {
    if(!shape(k,v) || d<=0 || d>DM || rr<0 || rr>127 || ru<0 || ru>127 || ro<0 || ro>276)return -1;
    int sa=298-44-rr-ru,sb=447-44-ro-ru;
    if(sa<0 || sb<0 || sa>=127 || sb>=127 || den<1 || den>16384)return 1;
    int n=k*v;
    Z co[7+2*DM],tmp,sum,off;
    for(int i=0;i<7+2*d;i++){
        if(mpz_set_str(co[i],coeff[i],16)!=0 || mpz_sgn(co[i].z)<0)return 2;
        int p=(i==1||i==2)?rr+ru:(i==5||i==6)?ro+ru:i>=7?ru:0;
        if(p)mpz_mul_2exp(co[i],co[i],p);
    }
    std::vector<W> vo(n*d),z(n*d);
    for(int i=0;i<n*d;i++){
        vo[i]=fromparts(vo_p+3*i);
        z[i]=fromparts(z_p+3*i);
        if(z[i]<0)return 3;
    }
    for(int m=0;m<v;m++)for(int j=m+1;j<v;j++){
        I del[DM],abs_del[DM],mass[DM];
        mpz_set(off,co[3]);
        for(int i=0;i<d;++i){
            I l=u[i*v+m],h=u[i*v+j];
            del[i]=l-h;
            abs_del[i]=mag(del[i]);
            mass[i]=mag(l)+mag(h);
            tmp.set(abs_del[i]);mpz_addmul(off,tmp,co[7+i]);
            tmp.set(mass[i]);mpz_addmul(off,tmp,co[7+d+i]);
        }
        for(int q=0;q<v;q++){
            W x=0,y=0,p=0;
            for(int i=0;i<d;++i){
                W t=r[q*d+i],at=t<0?-t:t;
                x+=at*abs_del[i]; y+=at*mass[i]; p+=t*del[i];
            }
            if(bits128(p<0?-p:p)>sa+52)return 4;
            int mj=(q*v+m)*v+j,jm=(q*v+j)*v+m;
            a[mj]=I(p>>sa); a[jm]=I((-p)>>sa);
            I loss=ceil_product(x,y,co[1],co[2],off,den,tmp,sum);
            if(!reasonable(a[mj]) || !reasonable(a[jm]) || loss<0 || loss>Q)return 5;
            ca[mj]=ca[jm]=loss;
        }
        for(int a0=0;a0<n;a0++){
            W x=0,y=0,p=0;
            for(int i=0;i<d;++i) {
                W t=z[a0*d+i];
                x+=t*abs_del[i]; y+=t*mass[i]; p+=vo[a0*d+i]*del[i];
            }
            if(bits128(p<0?-p:p)>sb+52)return 6;
            int mj=(m*n+a0)*v+j,jm=(j*n+a0)*v+m;
            b[mj]=I(p>>sb);b[jm]=I((-p)>>sb);
            I loss=ceil_product(x,y,co[5],co[6],nullptr,den,tmp,sum);
            if(!reasonable(b[mj])||!reasonable(b[jm])||loss<0||loss>Q)return 7;
            eb[mj]=eb[jm]=loss;
        }
    }
    return 0;
}

inline Iv scaled(u64 gap,int p,const u64* coeff) {
    if(!gap)return {Q,Q};
    if(uwide(gap)>=(uwide(64)<<p))return {0,1};
    // x = gap EXACTLY, unlike the RN subtraction in exp_gap().
    u64 j=gap>>(p-5);
    u64 y=(gap-(j<<(p-5)))<<(F-p);
    u64 l=0,r=S;
    for(int a=10;a>=1;--a){
        uwide lo=uwide(y)*r,hi=uwide(y)*l;
        u64 next=S-(lo ? u64(((lo-1)>>F)/a)+1 : 0);
        r=S-u64((hi>>F)/a);
        l=next;
    }
    const u64* t=coeff+3*j;
    int shift=int(t[2])+F-44; // can exceed 127 for very small U
    I L=0,R=1;
    if(shift<128){
        L=I((uwide(l)*t[0])>>shift);
        R=1+I(((uwide(r)*t[1]-1)>>shift));
    }
    I e=I(((uwide(gap)<<20)-1)>>p)+1; // ceil(2^44 * g * 2^-24)
    I step=Q>>24;
    return {max<I>(0,down(down(L,Q-e),Q-step)-1),
            min<I>(Q,I((W(R)*(Q+step)+Q-e-1)/(Q-e))+1)};
}

EXPORT int weight_batch(int p,const u64* grid,const u64* gaps,int count,I* output){
    if(p<5 || p>58 || count<0)return -1;
    for(int i=0;i<count;++i){
        auto z=scaled(gaps[i],p,grid);
        output[2*i]=z.l;
        output[2*i+1]=z.h;
    }
    return 0;
}

EXPORT int weight_row(int k,int v,int q,int p,const I* scores,const u64* grid,I* output) {
    if(!shape(k,v)||q<0||q>=v||p<5||p>58)return -1;
    int last=(k-1)*v+q;
    I c=scores[last];
    for(int m=0;m<v;m++){
        for(int i=0;i<k-1;++i)c=max(c,scores[i*v+m]);
        if(m<q)continue;
        for(int i=0;i<k;++i)for(int t=0;t<=(i<k-1?m:0);++t){
            int offset=i<k-1 ? i*v+t : last;
            if(c<scores[offset])return -2;
            Iv z=scaled(u64(W(c)-scores[offset]),p,grid);
            int pos=2*(m*k*v+offset);
            if(z.l<0 || z.l>z.h || z.h>Q)return -3;
            output[pos]=z.l;output[pos+1]=z.h;
        }
    }
    return 0;
}

struct Triple {
    I joint,signal,neg;
    Triple operator+(const Triple& o)const{return {joint+o.joint,signal+o.signal,neg+o.neg};}
    Triple operator-(const Triple& o)const{return {joint-o.joint,signal-o.signal,neg-o.neg};}
    Triple take(const Triple& o)const{return {min(joint,o.joint),min(signal,o.signal),min(neg,o.neg)};}
};
constexpr Triple invalid={BIG,BIG,BIG};
struct DataSet {
    const I *a,*b,*ca,*eb,*delta,*weights;
    int q,m,k,v;
    DataSet(const I** t,const I* h,int q,int m,int k,int v):a(t[0]+(q*v+m)*v),
        b(t[1]+m*k*v*v),ca(t[2]+(q*v+m)*v),eb(t[3]+m*k*v*v),
        delta(t[4]),weights(h+2*m*k*v),q(q),m(m),k(k),v(v) {}
    Triple at(int i,int token,int j) const{
        int s=i*v+token;
        Iv z={delta[2*i],delta[2*i+1]},h={weights[2*s],weights[2*s+1]};
        I l=b[s*v+j],e=eb[s*v+j];
        return {lower(lower(a[j]-ca[j],z)+l-e,h),lower(lower(a[j],z)+l,h),
                -upper(up(ca[j],z.h)+e,h)};
    }
};

struct Entry {I best, forced;};
// Costs are at most (128+1)*(2+1)*Q per local term. The working sums and
// differences for k<=32 all fit signed 64-bit and stay below BIG.
inline void all_counts(Entry* row,int width,int count,I base,I* out) {
    std::sort(row,row+width,[](const Entry& a,const Entry& b){return a.best<b.best;});
    I suffix[KM+1];
    suffix[width]=BIG;
    for(int i=width-1;i>=0;i--)suffix[i]=min(row[i].forced,suffix[i+1]);
    I price=BIG;
    for(int n=1;n<=count;n++){
        const Entry& e=row[n-1];
        base+=e.best;
        price=min(price,e.forced-e.best);
        out[n]=base+min(price,suffix[n]-e.best);
    }
}

inline void record(I* out,Triple val,int j) {
    I f3=val.signal+val.neg;
    if(val.joint<out[0]){out[0]=val.joint;out[3]=j;}
    if(f3<out[1]){out[1]=f3;out[4]=j;}
    out[2]=min(out[2],val.signal);
}

// Output order [m,t]. Result [m,n,r,{F4,F3,signal,witness F4,witness F3}].
// r=0 is the root (all ranks combined) or the unique n=0 case.
EXPORT int prove_row(int k,int v,int q,int policy,const I** t,const I* weights,I* order,I* out) {
    if(!shape(k,v)||q<0||q>=v||policy<0||policy>1)return -1;
    std::vector<Triple> dif(v*k*v);
    for(int m=q;m<v;++m){
        DataSet info(t,weights,q,m,k,v);
        const int width=k-1,limit=m==0?0:width-int(q<m);
        I *perm=order+m*v,*dest=out+m*k*v*5;
        Triple base[VM];
        I risk[VM];
        std::fill_n(risk,m,BIG);
        std::iota(perm,perm+m,0);
        for(int j=0;j<v;j++)if(j!=m){
            Triple fixed[KM];
            base[j]=info.at(width,q,j);
            for(int i=0;i<width;i++){
                fixed[i]=info.at(i,m,j);
                base[j]=base[j]+fixed[i];
            }
            for(int token=0;token<m;token++){
                I x=BIG;
                for(int i=0;i<width;i++){
                    auto z=info.at(i,token,j)-fixed[i];
                    dif[(j*v+token)*k+i]=z;
                    x=min(x,z.joint);
                }
                risk[token]=min(risk[token],base[j].joint+x);
            }
        }
        if(policy)std::sort(perm,perm+m,[&](I a,I b){
            return risk[a]==risk[b]?a<b:risk[a]>risk[b];
        });
        for(int j=0;j<v;++j)if(j!=m){
            record(dest,base[j],j);
            if(!limit)continue;
            Triple lowest[KM],combined[KM];
            std::fill_n(lowest,width,invalid);
            std::fill_n(combined,k,invalid);
            for(int r=1;r<=m;r++){
                Entry a[KM],b[KM],c[KM];
                I f[KM],g[KM],h[KM];
                for(int i=0;i<width;i++){
                    Triple x=dif[(j*v+perm[r-1])*k+i];
                    Triple y=lowest[i]=lowest[i].take(x);
                    a[i]={y.joint,x.joint};
                    b[i]={y.signal,x.signal};
                    c[i]={y.neg,x.neg};
                }
                all_counts(a,width,limit,base[j].joint,f);
                all_counts(b,width,limit,base[j].signal,g);
                all_counts(c,width,limit,base[j].neg,h);
                for(int n=1;n<=limit;n++){
                    Triple val={f[n],g[n],h[n]};
                    if(g[n]+h[n]>f[n]||f[n]>g[n])return -2;
                    record(dest+(n*v+r)*5,val,j);
                    combined[n]=combined[n].take(val);
                }
            }
            for(int n=1;n<=limit;n++)record(dest+n*v*5,combined[n],j);
        }
    }
    return 0;
}
} // namespace scale

namespace scale {
EXPORT int coarse_row(int k,int v,int q,const I** t,const I* weights,I* out) {
    if(!shape(k,v)||q<0||q>=v)return -1;
    for(int m=q;m<v;m++){
        DataSet info(t,weights,q,m,k,v);
        int width=k-1,limit=m==0?0:width-int(q<m);
        for(int j=0;j<v;j++)if(j!=m){
            I f[KM],g[KM],e[KM];
            Triple total=info.at(width,q,j);
            for(int i=0;i<width;i++){
                auto fixed=info.at(i,m,j);
                total=total+fixed;
                if(!limit)continue;
                Triple best=invalid;
                for(int token=0;token<m;token++)best=best.take(info.at(i,token,j));
                best=best-fixed;
                f[i]=best.joint;g[i]=best.signal;e[i]=best.neg;
            }
            record(out+m*k*5,total,j);
            if(!limit)continue;
            std::sort(f,f+width);std::sort(g,g+width);std::sort(e,e+width);
            for(int n=1;n<=limit;n++){
                total=total+Triple{f[n-1],g[n-1],e[n-1]};
                record(out+(m*k+n)*5,total,j);
            }
        }
    }
    return 0;
}
} // namespace scale
