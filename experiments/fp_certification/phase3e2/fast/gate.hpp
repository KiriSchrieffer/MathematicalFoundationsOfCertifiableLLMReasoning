// One column pair of extrema over all competitors for each slot/endpoint.
// Cost per q is O(k v^2). For a different target we need only the runner-up.
#pragma once
namespace certify {
struct MaxTwo {
    W first=-(W(1)<<120),second=-(W(1)<<120);
    int position=-1;
    inline void offer(W x,int j){
        if(x>first){second=first;first=x;position=j;}
        else if(x>second)second=x;
    }
    inline W other(int j)const{return position==j?second:first;}
};
inline uint64_t gate(int k,int v,int q,const I** c,const I* h){
    constexpr I Q=I(1)<<44;
    const I* A=c[7]+2*q*v;
    const I* B=c[8];
    MaxTwo scores[5*64][2];
    for(int i=0;i<k;i++){
        for(int t=0;t<v;t++){
            if(i==k-1 && t!=q)continue;
            int s=i*v+t;
            for(int j=0;j<v;j++){
                W u=W(B[2*(s*v+j)+1])*Q;
                for(int e=0;e<2;e++)scores[s][e].offer(W(A[2*j+1])*c[4][2*i+e]+u,j);
            }
        }
    }
    uint64_t skip=0;
    for(int m=q;m<v;m++){
        I sum=0,adjust=(q==m?0:scale::BIG);
        for(int i=0;i<k;i++){
            I best=scale::BIG,high=0;
            int last=i==k-1;
            for(int t=last?q:0;t<=(last?q:m);t++){
                int s=i*v+t;
                W low=min(W(A[2*m])*c[4][2*i]-scores[s][0].other(m),
                          W(A[2*m])*c[4][2*i+1]-scores[s][1].other(m));
                I value=I(low>>44)+B[2*(s*v+m)];
                const I* x=h+2*(m*k*v+s);
                I theta=lower(value,{x[0],x[1]});
                best=min(best,theta);
                if(t==m)high=theta;
            }
            if(!last)adjust=min(adjust,high-best);
            sum+=best;
        }
        if(sum+adjust>=16)skip|=uint64_t(1)<<m;
    }
    return skip;
}
} // namespace certify
