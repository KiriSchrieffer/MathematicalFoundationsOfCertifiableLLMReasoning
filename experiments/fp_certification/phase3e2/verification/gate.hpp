// Recompute the strongest opposing column, excluding the target via a
// prefix and suffix pass. Require a prefix maximum using a two-state DP.
#pragma once
namespace sparse_check {
using namespace scale_check;
inline uint64_t gate(int k,int v,int q,const L** c,const L* weights){
    using X=__int128;
    constexpr X bottom=-(X(1)<<120);
    L loose[64]={},seen[64],cost[64][64];
    std::fill_n(seen,v,unreachable);
    for(int i=0;i<k;i++){
        for(int s=0;s<v;s++){
            if(i==k-1&&s!=q)continue;
            int shift=2*(i*v+s)*v;
            L minTerm[64];
            std::fill_n(minTerm,v,unreachable);
            for(int e=0;e<2;e++){
                X best[65],after=bottom;
                best[0]=bottom;
                for(int j=0;j<v;j++){
                    X z=X(c[7][2*(q*v+j)+1])*c[4][2*i+e]+X(c[8][shift+2*j+1])*R;
                    best[j+1]=std::max(best[j],z);
                }
                for(int m=v-1;m>=std::max(s,q);--m){
                    X target=X(c[7][2*(q*v+m)])*c[4][2*i+e]+X(c[8][shift+2*m])*R;
                    X exact=target-std::max(after,best[m]);
                    L val=exact<0 ? -L((R-1-exact)/R):L(exact/R);
                    minTerm[m]=std::min(minTerm[m],val);
                    X rhs=X(c[7][2*(q*v+m)+1])*c[4][2*i+e]+X(c[8][shift+2*m+1])*R;
                    after=std::max(after,rhs);
                }
            }
            for(int m=std::max(s,q);m<v;m++)
                cost[m][s]=inf(minTerm[m],weights+2*((m*k+i)*v+s));
        }
        for(int m=q;m<v;m++){
            if(i==k-1){
                if(q==m)seen[m]=std::min(seen[m],loose[m]);
                if(seen[m]!=unreachable)seen[m]+=cost[m][q];
                continue;
            }
            L high=cost[m][m],low=unreachable;
            for(int t=0;t<m;t++)low=std::min(low,cost[m][t]);
            L old=seen[m];
            if(old!=unreachable)seen[m]=old+std::min(high,low);
            if(loose[m]!=unreachable)seen[m]=std::min(seen[m],loose[m]+high);
            if(low!=unreachable && loose[m]!=unreachable)loose[m]+=low;
            else loose[m]=unreachable;
        }
    }
    uint64_t approved=0;
    for(int m=q;m<v;m++)if(seen[m]!=unreachable&&seen[m]>=16)approved|=uint64_t(1)<<m;
    return approved;
}
} // namespace sparse_check
