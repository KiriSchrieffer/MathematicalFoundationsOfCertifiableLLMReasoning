// Finite-root feasibility study. Same signed lower tables and same forward graph as S1.
// No true labels. Reverse m and j in the projection table, never the root or the scores.
#include "../../phase3e2/scale/choice.cpp"
#include "../../phase3e2/verification/choice.cpp"

namespace bridge {
using namespace choice;
using U=uint64_t;

inline mask bad(const Root& g,int a,int m){
    if(!(g.A&bit(a)))return bit(a);
    return ((bit(m)-1)^g.A)&~g.D[a];
}
inline void emit(U* out,mask x) {
    out[0]=U(x);
    out[1]=U(x>>64);
}
inline mask fetch(const U* out){return mask(out[0])+(mask(out[1])<<64);}

// Re-express sum_i rev_i <= 15 as 31 - sum_i rev_i >= 16.
// Every term rev_i is a signed LOWER bound, rounded toward minus infinity.
static void proposal(int k,int v,int q,int m,const I** t,const I* weights,U* out) {
    int w=k-1,cap=m?w-int(q<m):0;
    Opp opp;
    Line hom[VM];
    I empty=BIG;
    for(int a=0;a<m;a++)hom[a].fill(BIG);
    for(int j=0;j<v;j++)if(j!=m) {
        const I* h=weights+2*m*k*v;
        const int first=(q*v+j)*v+m;
        auto cost=[&](int i,int x) {
            int s=i*v+x;
            int idx=(j*k*v+s)*v+m;
            Iv dc={t[4][2*i],t[4][2*i+1]}, hw={h[2*s],h[2*s+1]};
            I rev=lower(lower(t[0][first]-t[2][first],dc)+t[1][idx]-t[3][idx],hw);
            return -rev;
        };
        I base=31+cost(w,q);
        Line fixed{},best;
        best.fill(BIG);
        for(int i=0;i<w;i++)base+=(fixed[i]=cost(i,m));
        empty=std::min(empty,base);
        if(!cap)continue;
        Axis y{base,0,std::vector<Line>(m)};
        for(int a=0;a<m;a++)for(int i=0;i<w;i++){
            I value=cost(i,a)-fixed[i];
            y.delta[a][i]=value;
            best[i]=std::min(best[i],value);
        }
        std::sort(best.begin(),best.begin()+w);
        I loss=base;
        for(int n=1;n<=cap;n++){
            loss+=best[n-1];
            if(loss<16)y.live|=flag(n);
        }
        if(!y.live)continue;
        for(int a=0;a<m;a++){
            Line col=y.delta[a];
            std::sort(col.begin(),col.begin()+w);
            I acc=base;
            for(int n=1;n<=cap;n++){
                acc+=col[n-1];
                hom[a][n]=std::min(hom[a][n],acc);
            }
        }
        opp.push_back(std::move(y));
    }
    emit(out+2*v,empty<16);
    if(!cap)return;
    Root roots[KM];
    restrict_pairs(m,w,cap,opp,hom,roots);
    for(int n=1;n<=cap;n++){
        U* p=out+n*2*(v+1);
        emit(p+2*v,!roots[n].safe);
        for(int a=0;a<m;a++)emit(p+2*a,bad(roots[n],a,m));
    }
}

// Independent positive maximization on reversed terms. No use of sort/forced-choice formulas.
// States encode the number of lows, and whether the designated symbol has occurred.
struct Direct {
    Line fixed{};
    std::vector<Line> low;
    I query;
    unsigned active=0;
    Direct(int m):low(m){}
    Line maximize(int length,int lim,const Line& options,const Line* hit=nullptr)const {
        Line free{},used{};
        used.fill(-BIG);
        free.fill(-BIG);
        free[0]=query;
        for(int i=0;i<length;i++){
            int top=std::min(i+1,lim);
            for(int n=top;n>0;n--){
                if(hit) {
                    I u=free[n-1]+(*hit)[i];
                    if(n<=i)u=std::max(u,used[n]+fixed[i]);
                    if(n>1)u=std::max(u,used[n-1]+options[i]);
                    used[n]=u;
                }
                I val=free[n-1]+options[i];
                if(n<=i)val=std::max(val,free[n]+fixed[i]);
                free[n]=val;
            }
            free[0]+=fixed[i];
        }
        return hit?used:free;
    }
};

static int verify(int k,int v,int q,int m,const I** t,const I* weights,const U* out) {
    int w=k-1,cap=m?w-int(q<m):0;
    unsigned pure[128]{},occupied=0;
    std::vector<Direct> live;
    for(int j=0;j<v;j++)if(j!=m) {
        scale_check::Terms term{t,weights+2*m*k*v,(q*v+j)*v+m,j*k*v*v+m,v};
        Direct d(m);
        d.query=term(w,q).joined;
        Line best;
        best.fill(-BIG);
        for(int i=0;i<w;i++){
            d.fixed[i]=term(i,m).joined;
            for(int a=0;a<m;a++){
                const I z=term(i,a).joined;
                best[i]=std::max(best[i],z);
                d.low[a][i]=z;
            }
        }
        auto all=d.maximize(w,cap,best);
        if(all[0]>=16)occupied|=1;
        for(int n=1;n<=cap;n++)if(all[n]>=16)d.active|=(1u<<n);
        if(!d.active)continue;
        occupied|=d.active;
        for(int a=0;a<m;a++){
            auto line=d.maximize(w,cap,d.low[a]);
            for(int n=1;n<=cap;n++)if(line[n]>=16)pure[a]|=(1u<<n);
        }
        live.push_back(std::move(d));
    }
    mask ref[KM][VM]{};
    for(int a=0;a<m;a++){
        for(int n=1;n<=cap;n++)if(pure[a]&(1u<<n))ref[n][a]|=mask(1)<<a;
        for(int b=0;b<m;b++){
            unsigned need=pure[b]&~pure[a]&~2u;
            if(!need)continue;
            for(const auto& d:live)if(need&d.active){
                Line z{};
                for(int i=0;i<w;i++)z[i]=std::max(d.low[a][i],d.low[b][i]);
                auto val=d.maximize(w,cap,z,&d.low[a]);
                for(int n=2;n<=cap;n++)if((need&(1u<<n))&&val[n]>=16){
                    ref[n][a]|=mask(1)<<b;
                    need&=~(1u<<n);
                }
                if(!need)break;
            }
        }
    }
    for(int n=0;n<k;n++)for(int a=0;a<=v;a++){
        mask expected=a==v?mask((occupied>>n)&1u):ref[n][a];
        if(fetch(out+2*(n*(v+1)+a))!=expected)return (a==v)?21:22;
    }
    return 0;
}

EXPORT int negative_row(int k,int v,int q,const I** t,const I* weights,U* out,int check){
    if(!shape(k,v)||q<0||q>=v||v>128||k>32)return 10;
    for(int m=0;m<v;m++){
        U* dst=out+2*m*k*(v+1);
        if(m<q){
            if(check)for(int n=0;n<2*k*(v+1);n++)if(dst[n])return 11;
            continue;
        }
        if(check) {
            int code=verify(k,v,q,m,t,weights,dst);
            if(code)return code;
        } else proposal(k,v,q,m,t,weights,dst);
    }
    return 0;
}
}  // namespace bridge
