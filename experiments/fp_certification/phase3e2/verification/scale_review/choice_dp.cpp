// Position-DP verifier for CHOICE. No model access, search code or producer formula.
#include <algorithm>
#include <cstdint>
#include <cstring>

using Wide=unsigned __int128;
struct Cell {
    Wide value,mask;
    bool live;
    inline void insert(Wide v, Wide z) {
        if(!live || v>value || (v==value && z>mask)) {
            value=v;mask=z;live=true;
        }
    }
};
struct Layer { Cell table[128][2][3]; };
static void pack(uint64_t* dst,Wide x){dst[0]=uint64_t(x);dst[1]=uint64_t(x>>64);}
#ifdef _WIN32
#define VIS extern "C" __declspec(dllexport)
#else
#define VIS extern "C"
#endif

VIS int position_dp(int m,int n,int s,const unsigned char* p,uint64_t* out){
    if(m<1 || m>127 || n<1 || n>19 || s<0 || s>m || n*(32-__builtin_clz(unsigned(m)))>125)return 1;
    for(int r=0;r<s;r++)if(p[r]<1 || p[r]>m || (r>0 && p[r-1]>=p[r]))return 2;
    Wide reward[128]{},prior=0;
    for(int r=1;r<=m;r++){
        Wide a=1;
        for(int i=0;i<n;i++)a*=r;
        reward[r]=a-prior;prior=a;
    }
    Layer layers[2]{};
    Layer *cur=&layers[0],*next=&layers[1];
    cur->table[0][0][0].insert(0,0);
    for(int r=m;r>=1;r--){
        int mx=std::min(s,m-r);
        std::memset(next,0,(std::min(s,m-r+1)+1)*sizeof(next->table[0]));
        for(int j=0;j<=mx;j++){
            bool take=j<s && r<=p[s-1-j];
            for(int prev=0;prev<2;prev++)for(int used=0;used<3;used++){
                const auto &c=cur->table[j][prev][used];
                if(!c.live)continue;
                int stop=used+(r<m && prev);
                if(stop<=2)next->table[j][0][stop].insert(c.value,c.mask);
                int add=used+(r<m && !prev);
                if(take && add<=2)next->table[j+1][1][add].insert(c.value+reward[r],c.mask|(Wide(1)<<(r-1)));
            }
        }
        std::swap(next,cur);
    }
    Cell best{};
    for(int b=0;b<=2;b++){
        for(int j=0;j<=s;j++)for(int e=0;e<2;e++){
            const auto &c=cur->table[j][e][b];
            if(c.live)best.insert(c.value,c.mask);
        }
        if(!best.live)return 3;
        pack(out+b*4,best.value);
        pack(out+b*4+2,best.mask);
    }
    return 0;
}
