// Generate exactly the complement of the best certified N/C/P rank word in
// each short root. Each sequence belongs to a unique q,m,n,r. No label input.
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static int power(int x,int p){int y=1;for(int i=0;i<p;i++)y*=x;return y;}
static void ensure(bool x){if(!x)throw std::logic_error("invalid rank");}
static int choose(int k,int n){int r=1;for(int i=1;i<=n;i++)r=r*(k+1-i)/i;return r;}
struct Root{
    int k,q,m;
    int len=0;
    int limit=0;
    uint32_t* dest;
    int order[64]{};
    int inverse[64]{};
    bool take[64]{};
    // Remaining slots, number of lows to insert, index of last-rank token,
    // still need to hit that token?, current base-64 prefix.
    void walk(int w,int n,int r,bool need,uint32_t a){
        if(w==0){
            ensure(!need&&n==0&&len<limit);
            dest[len++]=64*a+q;return;
        }
        if(w>n)walk(w-1,n,r,need,64*a+m);
        if(!n)return;
        int start=need&&n==1?r:0;
        for(int t=start;t<=r;t++)
            walk(w-1,n-1,r,need&&t!=r,64*a+order[t]);
    }
    void add(int n,const int16_t* proof){
        int best=-1,which=0;
        for(int j=0;j<3;j++){
            int val=0;
            for(int i=0;i<m;i++){
                int yes=proof[7*i+2*j+2];
                ensure(yes==0||yes==1);
                val+=yes*(power(i+1,n)-power(i,n));
            }
            if(val>best){which=j;best=val;}
        }
        if(best==power(m,n))return;
        uint64_t used=0;
        for(int i=0;i<m;i++){
            int a=which?proof[7*i+2*which+1]:i;
            ensure(0<=a&&a<m&&!(used>>a&1));
            used|=uint64_t(1)<<a;
            order[i]=a;inverse[a]=i;
            take[i]=proof[7*i+2*which+2]==1;
        }
        int before=len;
        for(int i=0;i<m;i++)if(!take[i])walk(k-1,n,i,true,0);
        ensure(len-before==choose(k-1,n)*(power(m,n)-best));
        // Verify by reconstructing membership backwards, without the recursive choices.
        for(int i=before;i<len;i++){
            uint32_t id=dest[i];
            ensure(int(id%64)==q);
            id/=64;
            int top=q,small=0,last=-1;
            for(int j=1;j<k;j++){
                int x=id%64;id/=64;
                top=std::max(top,x);
                if(x<m){small++;last=std::max(last,inverse[x]);}
            }
            ensure(id==0&&top==m&&small==n&&last>=0&&!take[last]);
        }
    }
};
API int rest(int k,int q,const int16_t* proof,int limit,uint32_t* dest){
    if((k!=4&&k!=5)||q<0||q>=64||limit!=power(64,k-1))return -1;
    try{
        Root f{};
        f.k=k;f.q=q;f.limit=limit;f.dest=dest;
        int total=0;
        for(int m=q;m<64;m++){
            f.m=m;
            const int16_t* record=proof+m*k*64*7;
            ensure(record[2]==0||record[2]==1);
            if(!record[2])f.walk(k-1,0,0,false,0);
            total++;
            if(!m)continue;
            for(int n=1;n<=k-1-int(q<m);n++){
                f.add(n,record+n*64*7);
                total+=choose(k-1,n)*power(m,n);
            }
        }
        ensure(total==limit);
        return f.len;
    }catch(...){return -2;}
}
