// C1-C3 exploration. DataSet reconstructs the exact same S1 local costs
// as scale_v1. All order searches see only fixed-point certificates.
#include "scale.cpp"
#include <array>

namespace choice {
using namespace scale;
using mask=unsigned __int128;
using Line=std::array<I,KM>;
constexpr int fields=7;
constexpr I cutoff=16;
struct Axis{
    I base;
    unsigned live;
    std::vector<Line> delta;
};
using Opp=std::vector<Axis>;
using Word=std::array<int,VM>;
using Signs=std::array<bool,VM>;
using row_t=int16_t;
inline int count(mask w){
    return __builtin_popcountll(uint64_t(w))+__builtin_popcountll(uint64_t(w>>64));
}
inline int pop(mask& w){
    int i=uint64_t(w)?__builtin_ctzll(uint64_t(w)):64+__builtin_ctzll(uint64_t(w>>64));
    w&=w-1;
    return i;
}
inline mask bit(int i){return mask(1)<<i;}
inline unsigned flag(int n){return 1u<<n;}

inline I joined(const DataSet& h,int i,int tok,int j){
    int s=i*h.v+tok;
    Iv z={h.delta[2*i],h.delta[2*i+1]},w={h.weights[2*s],h.weights[2*s+1]};
    return lower(lower(h.a[j]-h.ca[j],z)+h.b[s*h.v+j]-h.eb[s*h.v+j],w);
}

// Compute all homogeneous obstacles and discard directions with a
// certificate for the entire coarse group. No token label is consulted.
inline I layout(const DataSet& h,int limit,Opp& opp,Line* hom){
    int m=h.m,width=h.k-1;
    I empty=BIG;
    for(int a=0;a<m;++a)hom[a].fill(BIG);
    for(int j=0;j<h.v;j++)if(j!=m){
        I base=joined(h,width,h.q,j);
        Line fixed{},best;
        best.fill(BIG);
        for(int i=0;i<width;i++){
            fixed[i]=joined(h,i,m,j);
            base+=fixed[i];
        }
        empty=min(empty,base);
        if(!limit)continue;
        Axis y{base,0,std::vector<Line>(m)};
        for(int a=0;a<m;a++)for(int i=0;i<width;i++){
            I x=joined(h,i,a,j)-fixed[i];
            y.delta[a][i]=x;
            best[i]=min(best[i],x);
        }
        std::sort(best.begin(),best.begin()+width);
        I value=base;
        for(int n=1;n<=limit;n++){
            value+=best[n-1];
            if(value<cutoff)y.live|=flag(n);
        }
        if(!y.live)continue;
        for(int a=0;a<m;a++){
            Line col=y.delta[a];
            std::sort(col.begin(),col.begin()+width);
            I acc=base;
            for(int n=1;n<=limit;n++){
                acc+=col[n-1];
                hom[a][n]=min(hom[a][n],acc);
            }
        }
        opp.push_back(std::move(y));
    }
    return empty;
}

// D[n][a] is a bitset of B symbols compatible with a. A is the
// bitset of homogeneous successes. D includes all B when n=1.
struct Root{
    mask A=0;
    mask D[VM]{};
    bool safe=true;
};

inline void restrict_pairs(int m,int w,int limit,const Opp& opp,const Line* hom,Root* roots) {
    unsigned prone[VM]{};
    const mask universe=bit(m)-1;
    for(int n=1;n<=limit;n++){
        auto& g=roots[n];
        for(int a=0;a<m;a++)if(hom[a][n]>=cutoff){
            g.A|=bit(a);prone[a]|=flag(n);
        }
        for(int a=0;a<m;a++)if(prone[a]&flag(n))g.D[a]=universe^g.A;
    }
    for(const auto& y:opp){
        for(int n=1;n<=limit;n++)if(y.live&flag(n))roots[n].safe=false;
        for(int a=0;a<m;a++)for(int b=0;b<m;b++)if(a!=b){
            unsigned need=prone[a]&~prone[b]&y.live&~flag(1);
            if(!need)continue;
            Entry row[KM];
            I out[KM];
            for(int i=0;i<w;i++)row[i]={min(y.delta[a][i],y.delta[b][i]),y.delta[a][i]};
            all_counts(row,w,limit,y.base,out);
            while(need){
                int n=__builtin_ctz(need);need&=need-1;
                if(out[n]<cutoff)roots[n].D[a]&=~bit(b);
            }
        }
    }
}

inline Word candidate(int m,const Root& g,Word& caps,Word& deg) {
    Word A{},order{};
    int s=0;
    for(int a=0;a<m;a++){
        deg[a]=(g.A&bit(a))?count(g.D[a]):-1;
        if(deg[a]>=0)A[s++]=a;
    }
    std::sort(A.begin(),A.begin()+s,[&](int a,int b){
        return deg[a]==deg[b]?a<b:deg[a]<deg[b];
    });
    mask prior[VM+1];
    prior[s]=(bit(m)-1)^g.A;
    for(int i=s-1;i>=0;i--)prior[i]=prior[i+1]&g.D[A[i]];
    int pos=0;
    caps.fill(-1);
    for(int i=0;i<=s;i++){
        mask add=prior[i]^(i?prior[i-1]:mask(0));
        while(add)order[pos++]=pop(add);
        if(i<s){
            order[pos++]=A[i];
            caps[i]=i+1+deg[A[i]];
        }
    }
    return order;
}

inline I forced(I total,I pivot,const Line& low,const Line& hit,int w){
    I extra=BIG;
    for(int i=0;i<w;i++)extra=min(extra,hit[i]-min(low[i],pivot));
    return total+extra;
}

inline Signs check_order(int m,int w,int n,const Word& order,const Opp& opp) {
    Signs good;
    good.fill(true);
    for(const auto& y:opp)if(y.live&flag(n)){
        Line low;low.fill(BIG);
        for(int s=0;s<m;s++){
            const auto& row=y.delta[order[s]];
            for(int i=0;i<w;i++)low[i]=min(low[i],row[i]);
            if(!good[s])continue;
            Line sorted=low;
            std::sort(sorted.begin(),sorted.begin()+w);
            I total=y.base+std::accumulate(sorted.begin(),sorted.begin()+n,I(0));
            if(total<cutoff&&forced(total,sorted[n-1],low,row,w)<cutoff)good[s]=false;
        }
    }
    return good;
}

inline bool exact(const Word& caps,const Signs& passes,int m){
    int a=0;
    for(int i=0;i<m;i++)if(passes[i]){
        if(a>=m || caps[a++]!=i+1)return false;
    }
    return a==m||caps[a]<0;
}

// Remove all currently isolated tokens at once. Otherwise discard one
// token increasing the weakest rival's lower bound the most; this
// fallback is a heuristic, not an optimality claim.
inline Word eliminate(int m,int w,int n,const Root& g,const Opp& opp,const Line* hom){
    Word solution{};
    mask left=bit(m)-1;
    int remaining=m;
    while(left){
        mask safe=left&g.A;
        const Axis* worst=nullptr;
        I bottom=BIG;
        for(const auto& y:opp)if(y.live&flag(n)){
            Line row;row.fill(BIG);
            for(mask walk=left;walk;){
                const auto& t=y.delta[pop(walk)];
                for(int i=0;i<w;i++)row[i]=min(row[i],t[i]);
            }
            Line a=row;
            std::sort(a.begin(),a.begin()+w);
            I bound=y.base+std::accumulate(a.begin(),a.begin()+n,I(0));
            if(bound>=cutoff)continue;
            if(bound<bottom){bottom=bound;worst=&y;}
            for(mask walk=safe;walk;){
                int token=pop(walk);
                if(forced(bound,a[n-1],row,y.delta[token],w)<cutoff)safe&=~bit(token);
            }
        }
        if(safe){
            left^=safe;
            while(safe)solution[--remaining]=pop(safe);
            continue;
        }
        if(!worst||remaining==1){
            while(left)solution[--remaining]=pop(left);
            continue;
        }
        Word owner{};
        Line first,second;
        first.fill(BIG);second.fill(BIG);
        for(mask walk=left;walk;){
            int token=pop(walk);
            const auto& a=worst->delta[token];
            for(int i=0;i<w;i++){
                if(a[i]<first[i]){
                    second[i]=first[i];first[i]=a[i];owner[i]=token;
                }else second[i]=min(second[i],a[i]);
            }
        }
        int take=-1;
        I price=bottom;
        mask candidates=0;
        for(int i=0;i<w;i++)if(first[i]<second[i])candidates|=bit(owner[i]);
        for(mask walk=left;walk;){
            int x=pop(walk);
            I rank=bottom;
            if(candidates&bit(x)){
                Line a=first;
                for(int i=0;i<w;i++)if(owner[i]==x)a[i]=second[i];
                std::sort(a.begin(),a.begin()+w);
                rank=worst->base+std::accumulate(a.begin(),a.begin()+n,I(0));
            }
            if(take<0 || rank>price || (rank==price &&
                   (hom[x][n]<hom[take][n]||(hom[x][n]==hom[take][n] && x>take)))){
                take=x;price=rank;
            }
        }
        left^=bit(take);
        solution[--remaining]=take;
    }
    return solution;
}

EXPORT int choose(int k,int v,int q,const I** c,const I* weights,row_t* out,I* counters) {
    if(!shape(k,v)||q<0||q>=v)return -1;
    for(int m=q;m<v;m++){
        DataSet info(c,weights,q,m,k,v);
        int w=k-1,limit=m?w-int(q<m):0;
        Opp opp;
        Line hom[VM];
        I zero=layout(info,limit,opp,hom);
        row_t* dst=out+m*k*v*fields;
        dst[2]=dst[4]=dst[6]=zero>=cutoff;
        counters[0]+=int(opp.size());
        if(!limit)continue;
        Root roots[KM];
        restrict_pairs(m,w,limit,opp,hom,roots);
        for(int n=1;n<=limit;n++){
            Root& g=roots[n];
            Word caps,deg,normal;
            std::iota(normal.begin(),normal.end(),0);
            Word plan=candidate(m,g,caps,deg);
            Signs baseline=check_order(m,w,n,normal,opp);
            Signs alt=check_order(m,w,n,plan,opp);
            Word improved=plan;
            Signs outcome=alt;
            counters[1]+=1;
            counters[2]+=int(g.safe);
            if(!exact(caps,alt,m)){
                ++counters[3];
                improved=eliminate(m,w,n,g,opp,hom);
                outcome=check_order(m,w,n,improved,opp);
            }
            if(exact(caps,outcome,m))++counters[4];
            for(int t=0;t<m;t++){
                row_t* row=dst+(n*v+t)*fields;
                row[0]=deg[t];row[1]=caps[t];row[2]=baseline[t];
                row[3]=plan[t];row[4]=alt[t];row[5]=improved[t];row[6]=outcome[t];
            }
        }
    }
    return 0;
}
} // namespace choice
