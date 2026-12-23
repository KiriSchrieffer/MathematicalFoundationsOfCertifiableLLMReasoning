// Two independent optimizers for a uniform, finite, low-symbol root, n<=4.
// Common inputs are the bad low-symbol sets, never per-order accepted masks.
#include <cstdint>
#include <vector>
#include <algorithm>
using U=std::uint64_t;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// Class-profile method. DP uses at most b transitions. Accept the largest
// mass under the allowed number, counting only the low-word positions.
API int quotient(int m,int n,int classes,const int* lengths,int nprofiles,
                 const int* code,const U* rows,int* out,int* selected) {
    if(m<1||m>63||n<1||n>4||classes<1||classes>m||nprofiles<0)return 1;
    int states=1,total=0;
    int stride[64],base[64],power[64];
    for(int i=0;i<classes;i++){
        stride[i]=states;
        if(lengths[i]<1||lengths[i]>m)return 2;
        total+=lengths[i];
        base[i]=lengths[i]+1;
        states*=base[i];
        if(states>200000)return 3;
    }
    if(total!=m)return 4;
    for(int i=0;i<=m;i++){
        power[i]=1;
        for(int j=0;j<n;j++)power[i]*=i;
    }
    std::vector<U> forbidden(states,0);
    for(int t=0;t<nprofiles;t++) {
        if(code[t]<=0||code[t]>=states||(rows[t]>>classes))return 5;
        forbidden[code[t]]|=rows[t];
    }
    // Union of occupied class flags over all profiles <= the current one.
    for(int j=0;j<classes;j++) {
        for(int s=0;s<states;s++) {
            if((s/stride[j])%base[j])forbidden[s]|=forbidden[s-stride[j]];
        }
    }
    const int span=2*m;
    std::vector<int> dp(states*span,-1);
    for(int b=0;b<span;b++)dp[b]=0;
    for(int s=1;s<states;s++){
        int rank=0,chosen[64],count=0;
        for(int a=0;a<classes;a++){
            int amount=s/stride[a]%base[a];
            if(amount)chosen[count++]=a;
            rank+=amount;
        }
        const int w=power[rank]-power[rank-1];
        int* dest=&dp[s*span];
        for(int j=0;j<count;j++) {
            int a=chosen[j];
            const int* before=&dp[(s-stride[a])*span];
            for(int b=0;b<m;b++) {
                int best=before[b];
                if(b)best=std::max(best,before[m+b-1]);
                dest[b]=std::max(dest[b],best);
            }
            if((forbidden[s]>>a)&1)continue;
            for(int b=0;b<m;b++) {
                int best=before[m+b];
                if(b)best=std::max(best,before[b-1]);
                if(best>=0)dest[m+b]=std::max(dest[m+b],best+w);
            }
        }
    }
    const int* end=&dp[(states-1)*span];
    for(int b=0;b<m;b++){
        out[b]=std::max(end[b],end[m+b]);
        int s=states-1,remaining=b,accept=end[m+b]>end[b];
        for(int r=m;r>=1;--r){
            const int prior=dp[s*span+m*accept+remaining]-accept*(power[r]-power[r-1]);
            bool found=false;
            for(int i=0;!found&&i<classes;i++){
                if(s/stride[i]%base[i]==0||(accept&&(forbidden[s]>>i&1)))continue;
                for(int bit=0;bit<=1;bit++){
                    int next=remaining-(bit!=accept);
                    if(next<0)continue;
                    if(dp[(s-stride[i])*span+bit*m+next]!=prior)continue;
                    selected[b*m+r-1]=2*i+accept;
                    s-=stride[i];
                    remaining=next;
                    accept=bit;
                    found=true;
                    break;
                }
            }
            if(!found||prior<0)return 6;
        }
        if(s!=0)return 7;
    }
    return 0;
}

// A distinct backwards computation for the small alphabets. Retain all
// labelled subsets, minimize rejected weight, require exactly b transitions.
// A rank is safe iff appending this vertex creates no new completed edge.
API int labelled(int m,int n,int count,const U* edges,int* out){
    if(m<1||m>17||n<1||n>4||count<0||count>(1<<m))return 1;
    const int states=1<<m,INF=1000000000;
    std::vector<int> hits(states,0);
    for(int i=0;i<count;i++) {
        if(!edges[i]||edges[i]>=U(states))return 2;
        hits[edges[i]]++;
    }
    for(int step=1;step<states;step*=2)
        for(int base=0;base<states;base+=2*step)
            for(int t=base;t<base+step;t++)hits[t+step]+=hits[t];
    std::vector<int> cost(states*2*m,INF);
    auto value=[&](int set,int budget,int bit)->int&{return cost[(set*m+budget)*2+bit];};
    int prior=0,w[18];
    for(int p=1;p<=m;p++){
        int all=1;
        for(int j=0;j<n;j++)all*=p;
        w[p]=all-prior;
        prior=all;
    }
    for(int s=states-1;s>0;s--){
        int rank=__builtin_popcount(unsigned(s));
        for(int rest=s;rest;rest&=rest-1) {
            int sub=s^(rest&-rest);
            bool safe=hits[s]==hits[sub];
            if(rank==m){
                value(sub,0,0)=w[rank];
                if(safe)value(sub,0,1)=0;
                continue;
            }
            for(int b=0;b<m-rank;b++) {
                int neg=value(s,b,0),pos=value(s,b,1);
                if(neg<INF){
                    value(sub,b,0)=std::min(value(sub,b,0),neg+w[rank]);
                    if(safe)value(sub,b+1,1)=std::min(value(sub,b+1,1),neg);
                }
                if(pos<INF){
                    value(sub,b+1,0)=std::min(value(sub,b+1,0),pos+w[rank]);
                    if(safe)value(sub,b,1)=std::min(value(sub,b,1),pos);
                }
            }
        }
    }
    int best=prior;
    for(int b=0;b<m;b++){
        best=std::min(best,std::min(value(0,b,0),value(0,b,1)));
        out[b]=prior-best;
    }
    return 0;
}
