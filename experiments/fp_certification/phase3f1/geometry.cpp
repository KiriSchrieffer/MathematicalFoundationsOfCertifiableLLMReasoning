// Exact sanity checks for the paired-root separation. No reference code calls.
// Ranks: place zero slots in a sequence, maintain the earliest feasible disjoint completion count.
// Axes: recursively split rectangles, first by cardinality/isomorphism on a matching,
// then by literal row and column subsets on arbitrary incidence matrices.
#include <algorithm>
#include <array>
#include <climits>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
static constexpr int INF=100000000,MAXR=160,MAXM=30;
static map<string,long long> stats;
static void check(bool yes,const char *name){if(!yes)throw runtime_error(name);}
static int Q(int k,int t){
    if(t==0)return 0;
    if(k==0)return INF;
    int a=t/k;return (k-t%k)*a*a+(t%k)*(a+1)*(a+1);
}
static int quoted(int m,int s,int b){
    int best=m*m;
    for(int p=0;p<=s;p++)for(int q=0;q<=s-p;q++){
        int left=b-(p!=0)-(q!=0);
        if(left<0)continue;
        best=min(best,2*s*s+2*p*p+q*q+2*(m-2*s)*q+Q(left/2,s-p-q));
    }
    return best;
}
static int axis(int m,int s,int b){
    if(!s)return 0;
    if(!b)return m*m;
    if(b==1)return m*s;
    if(b==3){
        int best=s*s;
        for(int x=1;x<=s;x++)best=min(best,(s-x)*(s-x)+x*(x+m-s));
        return best;
    }
    return Q(b/2,s);
}
static int boundary(int s){
    // Least nonnegative integer a for which 2q(a-p)+p^2>=0 on p+q<=s.
    for(int a=0;a<=s;a++){
        bool ok=true;
        for(int p=0;p<s;p++)if(2*(s-p)*(a-p)+p*p<0){ok=false;break;}
        if(ok)return 2*s+a;
    }
    throw runtime_error("threshold");
}
using Layer=array<array<array<int,2>,MAXR+1>,MAXR/2+1>;
static void reset(Layer& s){for(auto& x:s)for(auto& y:x)y={INF,INF};}
static void rank_check(){
    Layer d,g;
    reset(d);
    d[0][0]={0,0};
    for(int i=1;i<=MAXR;i++){
        reset(g);
        for(int t=0;t<=(i-1)/2;t++)for(int b=0;b<i;b++)for(int prev=0;prev<2;prev++){
            int current=d[t][b][prev];
            if(current==INF)continue;
            int j=t+(2*(t+1)<=i);
            g[j][b+(prev==1)][0]=min(g[j][b+(prev==1)][0],current+2*i-1);
            g[t][b+(prev==0)][1]=min(g[t][b+(prev==0)][1],current);
        }
        d=g;
        for(int s=1;s<=i/2;s++){
            int best=i*i;
            bool even=true;
            int b0=boundary(s);
            for(int b=0;b<=i;b++){
                for(int t=s;t<=i/2;t++)best=min({best,d[t][b][0],d[t][b][1]});
                int W=axis(i,s,b);
                if(b<=2*s+1)check(best==quoted(i,s,b),"rank formula");
                if(b>=2*s)check(best==2*s*s+s,"saturation");
                if(b==1)check((best<W)==(i>4*s)&&(best==W)==(i==4*s),"sign one");
                if(b>=2)check(best>W,"sign two");
                if(b&&!(b%2)){
                    even&=best-W==2*s*s;
                    if(i>=3*s)check(best-W==2*s*s,"original even identity");
                    if(i>=b0)check(best-W==2*s*s,"sharper even identity");
                    if(b==2&&i<b0)check(best-W<2*s*s,"necessity via two cuts");
                }
                if(i>=3*s&&(b&1)){
                    int formula=INF;
                    for(int p=0;p<=s;p++)formula=min(formula,2*s*s+2*p*p+Q(b/2,s-p));
                    check(best==formula,"odd simplification");
                }
                stats["rank_costs"]++;
            }
            check(even==(i>=b0),"if and only if");
            stats["parameters"]++;
            if(i<3*s&&even)stats["stronger_regime"]++;
        }
    }
}
// All trees whose bad entries are a matching, including rectangular subproblems.
static int memo[MAXM+1][MAXM+1][1+MAXM/2][MAXM+1];
static int tile(int r,int c,int s,int b){
    if(!s)return 0;
    if(!b)return r*c;
    if(r>c)swap(r,c);
    int &res=memo[r][c][s][b];
    if(res)return res;
    res=r*c;
    for(int axisid=0;axisid<2;axisid++){
        for(int a=1;a<=r/2;a++)for(int x=max(0,s-(r-a));x<=min(s,a);x++){
            for(int e=0;e<b;e++){
                int sum=tile(a,c,x,e)+tile(r-a,c,s-x,b-1-e);
                if(sum<res)res=sum;
            }
        }
        swap(r,c);
    }
    return res;
}
static void matching(){
    for(int m=1;m<=MAXM;m++)for(int s=1;s<=m/2;s++){
        for(int b=0;b<=2*s;b++){
            check(axis(m,s,b)==tile(m,m,s,b),"axis formula");
            stats["matching_tree_costs"]++;
        }
    }
}
static int bits(int x){return __builtin_popcount(x);}
struct Axes{
    int m;
    array<int,7> blocks{};
    int v[64][64][7]{};
    int visit[64][64][7]{};
    int serial=0;
    explicit Axes(int k):m(k){}
    int value(int a,int b,int p){
        int &mark=visit[a][b][p];
        int &best=v[a][b][p];
        if(mark==serial)return best;
        mark=serial;
        bool clean=true;
        for(int x=a;x;x&=x-1)if(blocks[__builtin_ctz(x)]&b){clean=false;break;}
        if(clean)return best=0;
        best=bits(a)*bits(b);
        if(!p)return best;
        for(int u=(a-1)&a;u;u=(u-1)&a)if(u<(u^a))
            for(int t=0;t<p;t++)best=min(best,value(u,b,t)+value(a^u,b,p-t-1));
        for(int u=(b-1)&b;u;u=(u-1)&b)if(u<(u^b))
            for(int t=0;t<p;t++)best=min(best,value(a,u,t)+value(a,b^u,p-t-1));
        return best;
    }
    void literal(int s,int start,int left){
        if(left){
            for(int t=start;t<=m*m-left;t++){
                int a=t/m,b=t%m;
                blocks[a]|=1<<b;
                literal(s,t+1,left-1);
                blocks[a]^=1<<b;
            }
            return;
        }
        serial++;
        bool directed=true;
        for(int i=0;i<m;i++)directed&=blocks[i]==(i<s?1<<(s+i):0);
        int full=(1<<m)-1;
        for(int b=0;b<=2*s;b++){
            int got=value(full,full,b);
            check(got<=axis(m,s,b),"worse than matching");
            if(directed)check(got==axis(m,s,b),"shared worst set");
            stats["labelled_axis_costs"]++;
        }
        stats["labelled_axis_layouts"]++;
        if(directed)stats["directed_matchings"]++;
    }
};
int main(){
    rank_check();matching();
    for(int m=2;m<=6;m++){
        vector<Axes> a;a.emplace_back(m);
        for(int s=1;s<=m/2;s++)a[0].literal(s,0,s);
    }
    int j=0;cout<<"{\"summary\":{";
    for(auto &item:stats)cout<<(j++?",":"")<<"\""<<item.first<<"\":"<<item.second;
    cout<<"},\"least_m_by_s\":[";
    for(int s=1;s<=MAXR/2;s++)cout<<(s>1?",":"")<<boundary(s);
    cout<<"]}\n";
}
