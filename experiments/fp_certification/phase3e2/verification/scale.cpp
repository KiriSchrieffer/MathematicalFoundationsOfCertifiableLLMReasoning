// Independent verifier for length stress tests. This file has no include
// dependency on the producer. Inputs are freshly reconstructed fixed-point
// constants; order and group statements can be arbitrary.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <array>
#ifdef _WIN32
#define VERIFY_EXPORT extern "C" __declspec(dllexport)
#else
#define VERIFY_EXPORT extern "C"
#endif
namespace scale_check {
using L=int64_t;
using X=__int128;
constexpr L R=L(1)<<44, unreachable=L(1)<<61;
struct Cost {
    L joined,coeff,minus;
    Cost plus(const Cost &t)const{return {joined+t.joined,coeff+t.coeff,minus+t.minus};}
    Cost minus_cost(const Cost &t)const{return {joined-t.joined,coeff-t.coeff,minus-t.minus};}
    Cost low(const Cost &t)const{
        return {std::min(joined,t.joined),std::min(coeff,t.coeff),std::min(minus,t.minus)};
    }
};
constexpr Cost high={unreachable,unreachable,unreachable};
inline L floormul(L x,L z){
    X p=X(x)*z;
    return p>=0?L(p/R):-L((R-1-p)/R);
}
inline L inf(L x,const L* ends){return floormul(x,ends[x<0]);}

struct Terms {
    const L **C;
    const L *h;
    int a,b,v;
    Cost operator()(int i,int token)const{
        int slot=i*v+token;
        L idx=b+slot*v;
        L signal=C[0][a], offset=C[1][idx], err=C[2][a], extra=C[3][idx];
        const L* d=C[4]+2*i;
        const L* w=h+2*slot;
        L joint=inf(signal-err,d)+offset-extra;
        L s=inf(signal,d)+offset;
        L neg=inf(-err,d)-extra;
        return {inf(joint,w),inf(s,w),inf(neg,w)};
    }
};

inline void update(L* result,Cost z,int j){
    if(z.joined<result[0]){result[0]=z.joined;result[3]=j;}
    if(z.coeff+z.minus<result[1]){result[1]=z.coeff+z.minus;result[4]=j;}
    if(z.coeff<result[2])result[2]=z.coeff;
}

VERIFY_EXPORT int check_row(int k,int v,int q,int policy,const L **t,const L* weights,
                            const L* order,L* result) {
    if(k<2||k>32||v<2||v>128||q<0||q>=v||policy<0||policy>1)return 1;
    for(int m=q;m<v;m++){
        const L* row=order+m*v;
        std::array<bool,128> chosen{};
        L risk[128];
        std::fill_n(risk,128,unreachable);
        for(int i=0;i<m;i++){
            if(row[i]<0 || row[i]>=m || chosen[row[i]])return 2;
            if(!policy && row[i]!=i)return 3;
            chosen[row[i]]=true;
        }
        for(int i=m;i<v;i++)if(row[i]!=-1)return 4;
        int limit=m>0 ? k-(q==m?1:2) : 0;
        L* group=result+m*k*v*5;
        for(int j=0;j<v;j++)if(j!=m){
            Terms at{t,weights+2*m*k*v,(q*v+m)*v+j,m*k*v*v+j,v};
            Cost fixed[32],minimum[32],root[32];
            Cost total=at(k-1,q);
            for(int i=0;i<k-1;i++){
                fixed[i]=at(i,m);
                total=total.plus(fixed[i]);
                minimum[i]=high;
            }
            update(group,total,j);
            std::fill_n(root,k,high);
            for(int r=1;r<=m;r++){
                Cost any[32],seen[32];
                // Base with only the final token. Each step adds a high cost
                // or a low cost. No subtraction of a high baseline in DP.
                any[0]=at(k-1,q);
                std::fill_n(any+1,k-1,high);
                std::fill_n(seen,k,high);
                for(int i=0;i<k-1;i++){
                    Cost hit=at(i,int(row[r-1]));
                    risk[r-1]=std::min(risk[r-1],total.joined+hit.joined-fixed[i].joined);
                    minimum[i]=minimum[i].low(hit);
                    for(int n=std::min(i+1,limit);n>=1;n--){
                        Cost x=any[n-1].plus(hit);
                        if(n<=i)x=x.low(seen[n].plus(fixed[i]));
                        if(n>1)x=x.low(seen[n-1].plus(minimum[i]));
                        seen[n]=x;
                        Cost y=any[n-1].plus(minimum[i]);
                        any[n]=(n>i)?y:y.low(any[n].plus(fixed[i]));
                    }
                    any[0]=any[0].plus(fixed[i]);
                }
                for(int n=1;n<=limit;n++){
                    root[n]=root[n].low(seen[n]);
                    update(group+(n*v+r)*5,seen[n],j);
                }
            }
            for(int n=1;n<=limit;n++)update(group+(n*v)*5,root[n],j);
        }
        if(policy)for(int i=1;i<m;i++)if(risk[i-1]<risk[i] ||
                (risk[i-1]==risk[i] && row[i-1]>=row[i]))return 5;
    }
    for(int m=0;m<q;m++)for(int t0=0;t0<v;t0++)if(order[m*v+t0]!=-1)return 6;
    return 0;
}
} // namespace scale_check
