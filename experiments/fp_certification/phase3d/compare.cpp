// Single-thread, outward fixed-point comparison. Never reads F0 or its labels.
// All data operands are independently range-checked by tables.py before entry.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

using I = int64_t;
using U = uint64_t;
using W = __int128;
using std::min;
using std::max;
constexpr int V=64, K=4, N=193, B=44;
constexpr I Q = I(1)<<B, INF = std::numeric_limits<I>::max()/4;
static_assert((-W(3)>>1)==-2, "need arithmetic signed shift");
inline I down(I a, I b) { return I((W(a)*b)>>B); }
inline I up(I a, I b) { return -down(-a,b); }
inline I mag(I x){return x>=0 ? x : -x;}
struct Iv { I l,h; };
inline I lower(I x, Iv w){return down(x, x<0?w.h:w.l);}
inline I upper(I x, Iv w){return up(x, x<0?w.l:w.h);}
inline I top(Iv x, Iv y){
    return max(max(up(x.l,y.l),up(x.l,y.h)), max(up(x.h,y.l),up(x.h,y.h)));
}
struct Data {
    const I *rank,*bounds,*real,*a,*b,*C,*E,*acol,*bcol,*Ccol,*Ecol,*delta;
    explicit Data(const I** t):rank(t[0]),bounds(t[1]),real(t[2]),a(t[3]),b(t[4]),
        C(t[5]),E(t[6]),acol(t[7]),bcol(t[8]),Ccol(t[9]),Ecol(t[10]),delta(t[11]){}
};
struct Edge {
    int type, first, count;
    bool live;
    I signal[V], penalty[V];
};
struct Slot {
    int token, next;
    Iv h,w;
};
struct Row {
    Slot slots[V];
    Edge edges[8];  // high/low x inside/outside x cutoff, with/without hit
    int length,used;
};
struct Path {int idx[4]; I count;};
struct Group {
    int q,m,n,mode,cut,pattern;
    U mask;
    int options[K][V], len[K], types[K][V];
    const I* rank;
    I need;

    explicit Group(const Data& d, const I *g) {
        q=int(g[0]);m=int(g[1]);n=int(g[2]);mask=U(g[3]);
        mode=int(g[4]);cut=int(g[5]);pattern=int(g[6]);
        rank=d.rank+q*N;
        need=8*n+1+mode*2+(cut>=0 ? 4:0);
        for(int i=0;i<4;++i) {
            len[i]=0;
            for(int t=0;t<V;++t){
                int typ=0;
                if(i==3) {if(t!=q)continue;}
                else {
                    if(t>m)continue;
                    bool low=t<m;
                    if(pattern>=0 && low!=bool((pattern>>i)&1))continue;
                    if(low){
                        if(n==0 || (cut>=0 && t>cut))continue;
                        bool outside=!(mask&(U(1)<<t));
                        if(!mode && outside)continue;
                        typ=8+(outside?2:0)+(t==cut?4:0);
                    }else if(n==3)continue;
                }
                options[i][len[i]]=t;
                types[i][len[i]++]=typ;
            }
        }
    }

    // Prune by min-max under the low-count constraint. Omitting hit requirements
    // here can only enlarge the candidate list. The paths below enforce them.
    int pivots(bool (&p)[N])const {
        int dp[4]={-1,N,N,N};
        for(int i=0;i<K;++i){
            int y[4]={N,N,N,N};
            for(int l=0;l<len[i];++l){
                int slot=i==3 ? N-1 : i*V+options[i][l];
                int s=int(rank[slot]);p[s]=true;
                int low=types[i][l]>>3;
                for(int c=low;c<=n;c++)y[c]=min(y[c],max(s,dp[c-low]));
            }
            std::copy(y,y+4,dp);
        }
        return dp[n];
    }

    // Equivalent to a four-layer DP. Each value in an edge class has identical
    // transition labels. Enumerate only reachable sequences of edge labels.
    void walk(int i,int state,I ways,Row* rows,Path &path,std::vector<Path>& out)const{
        if(i==4){
            if(state==need){
                path.count=ways;
                out.push_back(path);
                for(int l=0;l<K;l++)rows[l].edges[path.idx[l]].live=true;
            }
            return;
        }
        for(int k=0;k<rows[i].used;k++){
            Edge &e=rows[i].edges[k];
            int count=(state>>3)+(e.type>>3);
            if(count>n || count+max(0,2-i)<n)continue;
            path.idx[i]=k;
            walk(i+1,(count<<3)|((state|e.type)&7),ways*e.count,rows,path,out);
        }
    }
    bool make(const Data& d,int pivot, Row* rows,std::vector<Path>& paths)const{
        paths.clear();
        for(int i=0;i<K;i++){
            Row& r=rows[i];r.length=r.used=0;
            for(int l=0;l<len[i];l++){
                int t=options[i][l],u=i==3 ? N-1 : i*V+t;
                if(rank[u]>pivot)continue;
                int type=types[i][l]+(rank[u]==pivot);
                int idx=0;
                while(idx<r.used && r.edges[idx].type!=type)++idx;
                if(idx==r.used){
                    Edge& e=r.edges[r.used++];
                    e.first=-1;e.count=0;e.type=type;e.live=false;
                }
                Edge &e=r.edges[idx];
                const I *hw=d.bounds+((q*N+pivot)*N+u)*4;
                r.slots[r.length]={t,e.first,{hw[0],hw[1]},{hw[2],hw[3]}};
                e.first=r.length++;
                ++e.count;
            }
            if(!r.used)return false;
        }
        Path path{};
        walk(0,0,1,rows,path,paths);
        return !paths.empty();
    }
};

template<int F>
void solve(const Data& d,const Group& g,Row *rows,const std::vector<Path>& paths,I *group_min) {
    // F1,F2 use the signed real margin numerator scaled by W=sum w.
    // F3,F4 use the actual rounded numerator scaled by D. Do not subtract
    // numerical margin magnitudes between these two pairs of methods.
    int m=g.m,q=g.q, qm=(q*V+m)*V;
    I Wmax=0, eps=0, L=d.delta[9], maxCol=0, colDiff=0, maxC=0, maxE=0;
    I signedError[V]={}, upperE[V]={}, bl[V]={}, bh[V]={};
    Iv drift={0,0};
    if constexpr(F==1)for(int j=0;j<V;++j)maxC=max(maxC,d.Ccol[q*V+j]);
    for(int i=0;i<K;i++){
        Iv di={d.delta[2*i],d.delta[2*i+1]};
        I maxw=0, de=0, minf=INF,maxf=-INF;
        I oneSide[V];
        if constexpr(F==2)std::fill(oneSide,oneSide+V,-INF);
        for(int l=0;l<rows[i].used;++l){
            Edge& edge=rows[i].edges[l];
            if(!edge.live)continue;
            std::fill(edge.signal,edge.signal+V,INF);
            if constexpr(F==3)std::fill(edge.penalty,edge.penalty+V,0);
            for(int k=edge.first;k!=-1;k=rows[i].slots[k].next){
                const Slot &slot=rows[i].slots[k];
                Iv h=slot.h,w=slot.w;
                int index=i*V+slot.token, bi=(m*K*V+index)*V, ri=(q*K*V+index)*V;
                if constexpr(F<=2){
                    maxw=max(maxw,w.h);
                    de=max(de,max(w.h-h.l,h.h-w.l));
                    minf=min(minf,down(h.l,di.l)-w.h);
                    maxf=max(maxf,up(h.h,di.h)-w.l);
                }
                for(int j=0;j<V;j++){
                    if constexpr(F==1) {
                        const I a=d.acol[q*V+j],b=d.bcol[index*V+j],r=d.real[ri+j];
                        colDiff=max(colDiff,max(mag(r-a-b-2),mag(r+1-a-b)));
                        maxCol=max(maxCol,max(mag(b),mag(b+1)));
                        maxE=max(maxE,d.Ecol[index*V+j]);
                    }
                    if(j==m)continue;
                    I value;
                    if constexpr(F<=2) {
                        I contrast=d.real[ri+m]-d.real[ri+j];
                        value=lower(contrast-1,w);
                        if constexpr(F==2) {
                            I a=d.a[qm+j],b=d.b[bi+j];
                            oneSide[j]=max(oneSide[j],upper(contrast+1-a,w)-lower(b,h));
                            upperE[j]=max(upperE[j],d.E[bi+j]);
                            bl[j]=min(bl[j],b);bh[j]=max(bh[j],b+1);
                        }
                    }else if constexpr(F==3) {
                        value=lower(lower(d.a[qm+j],di)+d.b[bi+j],h);
                        I loss=upper(up(d.C[qm+j],di.h)+d.E[bi+j],h);
                        edge.penalty[j]=max(edge.penalty[j],loss);
                    }else{
                        value=lower(lower(d.a[qm+j]-d.C[qm+j],di)+d.b[bi+j]-d.E[bi+j],h);
                    }
                    edge.signal[j]=min(edge.signal[j],value);
                }
            }
        }
        if constexpr(F<=2){
            Wmax+=maxw;eps+=de;drift.l+=minf;drift.h+=maxf;
            if constexpr(F==2)for(int j=0;j<V;j++)if(j!=m)signedError[j]+=oneSide[j];
        }
    }
    I uniform=0;
    if constexpr(F==1)
        uniform=up(Wmax,colDiff+maxC+up(L,maxE))+up(eps+up(L,max(mag(drift.l),mag(drift.h))),maxCol);
    for(int j=0;j<V;j++){
        if(j==m)continue;
        I sig=INF,err=0;
        for(const Path& path:paths){
            I v=0,e=0;
            for(int i=0;i<K;i++){
                Edge& edge=rows[i].edges[path.idx[i]];
                v+=edge.signal[j];
                if constexpr(F==3)e+=edge.penalty[j];
            }
            sig=min(sig,v);
            if constexpr(F==3)err=max(err,e);
        }
        if constexpr(F==1)err=2*uniform;
        if constexpr(F==2) {
            Iv interval={down(bl[j],L),up(bh[j],L)};
            err=signedError[j]+top(drift,interval)+up(Wmax,d.C[qm+j]+up(L,upperE[j]));
        }
        group_min[j]=min(group_min[j],sig-err);
    }
}

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
API int measure(const I** tables, const I *groups,int length,int method,I *results){
    Data d(tables);
    if(method<1 || method>4)return 1;
    std::vector<Path> paths;
    Row rows[K];
    for(int k=0;k<length;k++){
        Group g(d,groups+7*k);
        bool p[N]={};
        int start=g.pivots(p);
        I* ret=results+(V+2)*k;
        ret[0]=ret[1]=0;
        std::fill(ret+2,ret+V+2,INF);
        for(int rank=start;rank<N;rank++){
            if(!p[rank] || !g.make(d,rank,rows,paths))continue;
            for(auto& path:paths)ret[0]+=path.count;
            ++ret[1];
            if(method==1)solve<1>(d,g,rows,paths,ret+2);
            if(method==2)solve<2>(d,g,rows,paths,ret+2);
            if(method==3)solve<3>(d,g,rows,paths,ret+2);
            if(method==4)solve<4>(d,g,rows,paths,ret+2);
        }
        if(!ret[0] || !ret[1])return 2;
        ret[2+g.m]=0;
    }
    return 0;
}
