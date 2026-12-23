// Independent replay of ordered supports, singleton exclusion and D(a).
// Dynamic programs with high/low options and a mandatory witness. Only
// verification/scale.cpp is included. No calls into order search.
#include "scale.cpp"

namespace check_choice {
using namespace scale_check;
using levels=std::array<L,32>;
using mask=unsigned __int128;
using shortint=int16_t;
inline unsigned bit(int n){return 1u<<n;}
inline mask word(int a){return mask(1)<<a;}
constexpr int W=7;

struct Direction{
    int k,m;
    L last;
    unsigned live=0;
    levels alone{};
    std::vector<levels> cost;
    Direction(int n,int a):k(n),m(a),cost(a){}

    // No witness for unconditioned rows. Never add to an unreachable cost.
    levels plain(const levels& low,int cap)const {
        levels values{};
        values[0]=last;
        for(int i=0;i<k-1;i++){
            for(int n=std::min(i+1,cap);n>0;--n){
                L next=values[n-1]+low[i];
                if(i>=n)next=std::min(next,values[n]+alone[i]);
                values[n]=next;
            }
            values[0]+=alone[i];
        }
        return values;
    }
    levels forced(const levels& low,const levels& hit,int cap)const{
        levels any{},seen{};
        any[0]=last;
        for(int i=0;i<k-1;i++){
            for(int n=std::min(i+1,cap);n>0;--n){
                L h=any[n-1]+hit[i];
                if(i>=n)h=std::min(h,seen[n]+alone[i]);
                if(n>1)h=std::min(h,seen[n-1]+low[i]);
                seen[n]=h;
                L a=any[n-1]+low[i];
                if(i>=n)a=std::min(a,any[n]+alone[i]);
                any[n]=a;
            }
            any[0]+=alone[i];
        }
        return seen;
    }
};

int verify_block(int k,int v,int q,int m,const L** t,const L* weights,const shortint* report) {
    int limit=m==0 ? 0 : k-1-int(q<m);
    std::vector<Direction> live;
    unsigned bad[128]{};
    L root=unreachable;
    for(int j=0;j<v;j++)if(j!=m){
        Terms value{t,weights+2*m*k*v,(q*v+m)*v+j,m*k*v*v+j,v};
        Direction a(k,m);
        a.last=value(k-1,q).joined;
        levels best;
        best.fill(unreachable);
        for(int i=0;i<k-1;i++){
            a.alone[i]=value(i,m).joined;
            for(int b=0;b<m;b++){
                a.cost[b][i]=value(i,b).joined;
                best[i]=std::min(best[i],a.cost[b][i]);
            }
        }
        auto all=a.plain(best,limit);
        root=std::min(root,all[0]);
        for(int n=1;n<=limit;n++)if(all[n]<16)a.live|=bit(n);
        if(!a.live)continue;
        for(int s=0;s<m;s++){
            auto cand=a.plain(a.cost[s],limit);
            for(int n=1;n<=limit;n++)if(cand[n]<16)bad[s]|=bit(n);
        }
        live.push_back(std::move(a));
    }
    const auto& input=report;
    if(input[2]!=(root>=16)||input[4]!=input[2]||input[6]!=input[2])return 10;
    // One bit per low count. A restriction is proved from the worst
    // reachable value on {a,b} with at least one a.
    unsigned exclude[128][128]{};
    for(int a=0;a<m;a++)for(int b=0;b<m;b++)if(a!=b){
        unsigned pending=bad[b]&~bad[a]&~bit(1);
        if(!pending)continue;
        for(auto& y:live)if(y.live&pending){
            levels low{};
            for(int i=0;i<k-1;i++)low[i]=std::min(y.cost[a][i],y.cost[b][i]);
            levels h=y.forced(low,y.cost[a],limit);
            for(int n=2;n<=limit;n++)if((pending&bit(n))&&h[n]<16){
                pending^=bit(n);exclude[a][b]|=bit(n);
            }
            if(!pending)break;
        }
    }
    for(int n=1;n<=limit;n++){
        const shortint* data=report+n*v*W;
        int degrees[128],count=0;
        for(int a=0;a<m;a++){
            int degree=-1;
            if(!(bad[a]&bit(n))){
                degree=0;
                for(int b=0;b<m;b++)
                    degree+=int((bad[b]&bit(n))&&!(exclude[a][b]&bit(n)));
                degrees[count++]=degree;
            }
            if(data[a*W]!=degree)return 11;
        }
        std::sort(degrees,degrees+count);
        for(int a=0;a<m;a++)
            if(data[a*W+1]!=(a<count?1+a+degrees[a]:-1))return 12;
        // For each submitted permutation the number at risk is fully
        // reconstructed independently of its provenance.
        for(int phase=0;phase<3;phase++){
            int col=2+2*phase;
            mask visited=0;
            int token[128];
            bool verdict[128];
            for(int r=0;r<m;r++){
                token[r]=phase?data[r*W+col-1]:r;
                if(token[r]<0 || token[r]>=m || (visited&word(token[r])))return 13;
                visited|=word(token[r]);
                verdict[r]=true;
            }
            for(auto& y:live)if(y.live&bit(n)){
                levels low;
                low.fill(unreachable);
                for(int r=0;r<m;r++){
                    const auto& x=y.cost[token[r]];
                    for(int i=0;i<k-1;i++)low[i]=std::min(low[i],x[i]);
                    if(verdict[r] && y.forced(low,x,n)[n]<16)verdict[r]=false;
                }
            }
            for(int r=0;r<m;r++)if(verdict[r]!=data[r*W+col])return 14;
        }
    }
    return 0;
}

VERIFY_EXPORT int replay_choices(int k,int v,int q,const L** t,const L* weights,const shortint* all) {
    if(k<2 || k>32 || v<2 || v>128 || q<0 || q>=v)return 1;
    for(int m=0;m<v;m++){
        auto report=all+m*k*v*W;
        for(int n=0;n<k;n++)for(int r=0;r<v;r++)for(int p=0;p<W;p++){
            bool valid=m>=q && (n==0?(r==0 && (p==2||p==4||p==6)):
                                  (n<=k-1-int(q<m) && r<m));
            if(!valid && report[(n*v+r)*W+p]!=-1)return 2;
        }
        if(m>=q){
            int result=verify_block(k,v,q,m,t,weights,report);
            if(result)return result;
        }
    }
    return 0;
}
} // namespace check_choice
