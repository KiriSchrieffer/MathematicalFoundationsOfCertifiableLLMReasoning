// Reference on sets of labelled supports. Directly list every order and rank word.
// The bundle test evaluates the quantifiers over GROUPS, with no call to an ordering solver.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using U=uint64_t; using W=uint32_t;
using Vec=array<int,6>;
static int pop(W x){return __builtin_popcount(x);}
static W bit(int i){return W(1)<<i;}
static int first(W x){return __builtin_ctz(x);}

static int pw(int x,int n){int v=1;for(int j=0;j<n;j++)v*=x;return v;}
static void check(bool b,const char* s){if(!b)throw runtime_error(s);}
static map<string,U> stats;
static map<string,string> examples;
static void sample(string tag,int m,int n,vector<int> edges,Vec v,Vec y,int i=-1,int j=-1){
    if(examples.count(tag))return;
    ostringstream x;
    x<<"{\"m\":"<<m<<",\"n\":"<<n<<",\"edges\":[";
    int sep=0;
    for(int a:edges)x<<(sep++?",":"")<<a;
    x<<"],\"x\":["; for(int a=0;a<m;a++)x<<(a?",":"")<<v[a];
    x<<"],\"y\":[";for(int a=0;a<m;a++)x<<(a?",":"")<<y[a];
    x<<"],\"arg1\":"<<i<<",\"arg2\":"<<j<<"}";
    examples[tag]=x.str();
}
struct Strategy{
    W accepts;int cuts,value,word;
};
struct Curve{
    Vec C{},Upp{};W united[6]={};W allopts[6]={};
};
static void small(int m,int n){
    const int M=1<<m;
    vector<int> supports;
    for(int z=1;z<M;z++)if(pop(z)<=n)supports.push_back(z);
    const int labels=int(supports.size()),families=1<<labels;
    check(labels<=15,"width");
    W domain=bit(labels)-1;
    int loc[32]={};
    for(int i=0;i<labels;i++)loc[supports[i]]=i;
    int cuts[32]={},val[32]={},w[6]={};
    int atom[32]={};
    for(int i=0;i<m;i++)w[i]=pw(i+1,n)-pw(i,n);
    for(int z=0;z<M;z++){
        cuts[z]=pop((z^(z>>1))&((M-1)>>1));
        for(int i=0;i<m;i++)if(z>>i&1)val[z]+=w[i];
    }
    // Literal ordered tuples, no binomial mass formula used for these tests.
    for(int x=0;x<pw(m,n);x++){
        int y=x,a=0; for(int j=0;j<n;j++){a|=bit(y%m);y/=m;}
        atom[loc[a]]++;
    }
    W shifted[32]={};
    for(int slots=0;slots<M;slots++)for(int word=0;word<M;word++){
        bool feasible=true;
        for(int i=0;i<m;i++)feasible&=pop(word>>i)<=pop(slots>>i);
        if(!feasible)continue;
        shifted[slots]|=bit(word);
        // Match selected positions to the last available slots. The unselected
        // symbols stay in order. Each marked predecessor set must only shrink.
        vector<int> ids,to,per(m,-1);
        for(int i=0;i<m;i++){
            if((slots>>i)&1)ids.push_back(i);
            if((word>>i)&1)to.push_back(i);
        }
        W remain=M-1;
        for(int j=int(to.size())-1;j>=0;j--){
            int a=ids.back();ids.pop_back();
            check(a>=to[j],"matching");
            per[to[j]]=a;remain^=bit(a);
        }
        int mx=-1;
        for(int i=0;i<m;i++){
            if(per[i]<0){per[i]=first(remain);remain^=bit(per[i]);}
            else check(mx<per[i],"unsafe forward shift");
            mx=max(mx,per[i]);
        }
        stats["shift_constructions"]++;
    }
    // Feasible words for every obstruction instance under the order definition.
    // For each permutation compute which ranks a support completes.
    vector<W> allowed(families);
    vector<int> p(m);iota(p.begin(),p.end(),0);
    map<W,Strategy> strategies;
    U perms=0;
    do{
        ++perms;
        int last[16]={};W own[6]={};
        for(int j=0;j<labels;j++){
            int i=m-1;while(!(int(bit(p[i]))&supports[j]))i--;
            last[j]=int(bit(i));own[i]|=bit(j);
        }
        for(int z=0;z<M;z++){
            W a=0;int mass=0;
            for(int j=0;j<m;j++)if(z>>j&1)a|=own[j];
            for(int i=0;i<labels;i++)if(a>>i&1)mass+=atom[i];
            check(mass==val[z],"word weight mismatch");
            if(!strategies.count(a)||strategies[a].cuts>cuts[z])strategies[a]={a,cuts[z],mass,z};
        }
        vector<int> hit(families);
        for(int e=0;e<families;e++){
            if(e)hit[e]=hit[e&(e-1)]|last[first(e)];
            W safe=M-1-hit[e];
            // Literal subwords of the safe ranks, not shifted positions.
            for(W z=safe;;z=(z-1)&safe){allowed[e]|=bit(z);if(!z)break;}
        }
    }while(next_permutation(p.begin(),p.end()));
    stats["order_word_checks"]+=perms*M*families;
    // Re-index strategies by inclusion. Storing each identical set only at its
    // least price is exact for inclusion tests under AT MOST b cuts.
    vector<Strategy> policies;
    for(auto &it:strategies)policies.push_back(it.second);
    vector<vector<int>> accepted(families);
    for(int i=0;i<(int)policies.size();i++){
        W complement=domain^policies[i].accepts;
        for(W j=complement;;j=(j-1)&complement){accepted[j].push_back(i);if(!j)break;}
    }
    vector<int> un(families),common(families,M-1);
    vector<array<W,6>> group(families);
    for(int s=1;s<families;s++){
        int q=s&(s-1),a=supports[first(s)];
        un[s]=un[q]|a;common[s]=common[q]&a;
    }
    for(int r=0;r<=m;r++)group[0][r]=r==5?W(-1):bit(1<<r)-1;
    vector<Curve> data(families);
    map<vector<int>,Vec> disjoint;
    vector<int> order(families);iota(order.begin(),order.end(),0);
    sort(order.begin(),order.end(),[&](int a,int b){return pop(a)==pop(b)?a<b:pop(a)<pop(b);});
    for(int H:order){
        vector<int> edges,lens;
        int width=0;
        for(int j=0;j<labels;j++)if(H>>j&1){
            edges.push_back(supports[j]);lens.push_back(pop(supports[j]));width+=lens.back();
        }
        if(H){
            array<W,6> before{};
            for(int g=H;g;g=(g-1)&H)if(common[g]){
                for(int r=0;r<m;r++)before[r]|=group[H^g][r];
            }
            for(int r=1;r<=m;r++){
                W z=group[H][r-1];
                group[H][r]=z|(z<<(1<<(r-1)));
                if(r>=pop(un[H]))group[H][r]|=before[r-1];
            }
        }
        check(group[H][m]==allowed[H],"T2a grouping is not equivalent");
        stats["complete_hypergraphs"]++;
        stats["word_equivalences"]+=M;
        Curve &row=data[H];
        W words=allowed[H];
        for(W z=words;z;z&=z-1){
            int word=first(z);
            check(!(shifted[word]&~words),"T1 simultaneous shift");
            for(int b=cuts[word];b<m;b++)row.C[b]=max(row.C[b],val[word]);
        }
        Vec via_sets{};bool maximum[6]={};
        for(int key:accepted[H]){
            auto a=policies[key];
            for(int b=a.cuts;b<m;b++){
                via_sets[b]=max(via_sets[b],a.value);
                row.united[b]|=a.accepts;
                if(row.C[b]==a.value)row.allopts[b]|=a.accepts;
            }
        }
        check(via_sets==row.C,"rank word and label set costs disagree");
        int good=0;
        for(int i=0;i<m;i++)if(!(H>>loc[bit(i)]&1))good|=bit(i);
        int bad=M-1-good;
        vector<int> compat;
        for(int i=0;i<m;i++)if(good>>i&1){
            int d=0;
            for(int j=0;j<m;j++)if(bad>>j&1)
                d+=n==1||!(H>>loc[bit(i)|bit(j)]&1);
            compat.push_back(d);
        }
        sort(compat.begin(),compat.end());
        int u=0;
        for(int i=0;i<(int)compat.size();i++)u|=bit(i+compat[i]);
        check(!(words&~shifted[u]),"T1 position constraint");
        for(W z=shifted[u];z;z&=z-1){
            int word=first(z);
            for(int b=cuts[word];b<m;b++)row.Upp[b]=max(row.Upp[b],val[word]);
        }
        row.Upp[0]=(H==0?pw(m,n):0);
        for(int key:accepted[H]){
            auto a=policies[key];
            int G=0;
            for(int i=0;i<m;i++)if(a.accepts>>loc[bit(i)]&1)G|=bit(i);
            W required=0;
            for(int i=0;i<m;i++)if(!(G>>i&1))required|=bit(loc[bit(i)]);
            bool prefix=true;
            W pairs=0;
            if(n>=2)for(int i=0;i<m;i++)if(G>>i&1)for(int j=0;j<m;j++)if(!(G>>j&1)){
                W code=bit(loc[bit(i)|bit(j)]);
                if(a.accepts&code)prefix=false;
                else pairs|=code;
            }
            for(int b=a.cuts;b<m;b++){
                bool contains=a.accepts==row.united[b];
                bool inferred=!(required&~W(H));
                if(!b)inferred=H||a.accepts==domain;
                else if(b==1&&G&&G<M-1&&n>=2)inferred&=!prefix||(G&un[H])==G;
                else if(b>=2)inferred&=!(pairs&~W(H));
                check(contains==inferred,"P1 one and two point criteria");
                maximum[b]|=contains;
                stats["P1_dominance"]++;
                if(b>=2&&contains&&n>=2){
                    W need=required|pairs;
                    for(W x=need;x;x&=x-1){
                        W reduced=need^bit(first(x));
                        check((data[reduced].united[b]&~a.accepts)!=0,"P1 point lower bound");
                        stats["P1_essential"]++;
                    }
                }
                if(b==m-1&&contains)check(a.value==row.Upp[b],"full universal count");
                if(a.value==row.Upp[b]&&!contains)
                    sample("value_not_inclusion",m,n,edges,row.C,row.Upp,b,a.accepts);
                if(a.value==row.C[b]&&!contains)sample("optimum_not_inclusion",m,n,edges,row.C,row.Upp,b,a.accepts);
                if(b==1&&contains&&a.value<row.Upp[b])
                    sample("one_cut_dominates_but_below_position",m,n,edges,row.C,row.Upp,b,a.accepts);
            }
        }
        check(maximum[m-1]==(row.C[m-1]==row.Upp[m-1]),"D2 equivalence");
        if(row.C[m-1]==row.Upp[m-1])check(row.C==row.Upp,"full equality did not lift to all budgets");
        // Direct pointwise access via the induced-edge criterion for all support types.
        W reach=0;
        for(int i=0;i<labels;i++){
            int used=0;
            for(int e:edges)if((e&supports[i])==e)used|=e;
            if(used!=supports[i])reach|=bit(i);
        }
        check(reach==row.united[m-1]&&reach==row.united[min(m-1,2)],"pointwise reachability");
        for(int b=0;b<m;b++){
            check(row.C[b]<=row.Upp[b],"T1 upper");
            if(row.C[b]<row.Upp[b])sample("optimistic_slack",m,n,edges,row.C,row.Upp,b);
            stats["budget_values"]++;
        }
        for(int v=H;v;v&=v-1){
            int del=first(v);
            Curve& sup=data[H^bit(del)];
            for(int b=0;b<m;b++){
                check(row.Upp[b]<=sup.Upp[b]&&row.C[b]<=sup.C[b],"T1 source monotonicity");
                stats["monotone_arcs_by_budget"]++;
                if(row.Upp[b]>sup.C[b])sample("inner_upper_above_true_optimum",m,n,edges,row.Upp,sup.C,b,supports[del]);
                if(row.Upp[b]<sup.C[b])sample("inner_upper_below_true_optimum",m,n,edges,row.Upp,sup.C,b,supports[del]);
            }
            if(row.C[m-1]==sup.C[m-1]&&row.C!=sup.C){
                sample("equal_at_saturation_only",m,n,edges,row.C,sup.C,supports[del]);
                stats["saturation_only_contradictions"]++;
            }
        }
        if(width<=m){
            sort(lens.begin(),lens.end());
            Vec target{};
            for(int z=0;z<M;z++){
                int done=0,volume=0;
                for(int j=1;j<=m;j++)if(!(z>>(j-1)&1)&&done<(int)lens.size()&&j>=volume+lens[done])
                    volume+=lens[done++];
                if(done==(int)lens.size())for(int b=cuts[z];b<m;b++)target[b]=max(target[b],val[z]);
            }
            for(int b=0;b<m;b++)check(target[b]<=row.C[b],"T2b lower envelope");
            if(pop(un[H])==width){
                check(target==row.C,"T2b disjoint equality");
                disjoint[lens]=target;
            }else{
                check(n>=2&&width>=2,"overlap");
                check(row.C[m-1]-target[m-1]>=w[width-1]-w[width-2],"T2b strict full gap");
                stats["overlap_strict"]++;
                if(m>2&&row.C[1]==target[1])sample("small_budget_can_tie",m,n,edges,row.C,target,1);
            }
            stats["sparse_profiles"]++;
        }
    }
    stats["different_disjoint_size_lists"]+=disjoint.size();
    stats["parameter_pairs"]++;
}

int main(){
    for(int m=1;m<=5;m++)for(int n=1;n<=(m==5?2:5);n++)small(m,n);
    cout<<"{\"summary\":{";int sep=0;
    for(auto &kv:stats)cout<<(sep++?",":"")<<"\""<<kv.first<<"\":"<<kv.second;
    cout<<"},\"examples\":{";sep=0;
    for(auto &kv:examples)cout<<(sep++?",":"")<<"\""<<kv.first<<"\":"<<kv.second;
    cout<<"}}\n";
}
