// Optional materialization, after the positive and negative proofs have
// been accepted. No computation of scores, logits, margins, or labels.
#include <cstdint>
#ifdef _WIN32
#define IDS extern "C" __declspec(dllexport)
#else
#define IDS extern "C"
#endif
using mask_t=uint64_t;
IDS int materialize(int k,int v,int q,const mask_t* rows,int size,const int16_t* status,
                    int n,uint32_t* dst,int limit){
    if(k<3||k>5||v<2||v>64||q<0||q>=v||size<0||limit<0||n<0||n>size)return -1;
    int offset=0,used=0;
    for(int i=0;i<size;i++){
        auto row=rows+i*4;
        if(row[3]){
            if(used>=n)return -2;
            if(!status[used++])continue;
        }
        int key=int(uint32_t(row[0]));
        if(key<0 || key/4096>=5*v || (v<64 && ((row[1]|row[2])>>v)))return -3;
        int f=key/4096%5;
        int xs[5]={0,0,0,0,0};
        int a=-1,b=-1;
        for(int t=k-2;t>=0;t--)if(k==3||t!=f){
            if(b<0)b=t;
            else if(a<0)a=t;
        }
        if(a<0||b<0)return -4;
        bool first=true;
        for(int t=0;t<k-1;t++)if(t!=a && t!=b){
            xs[t]=first?(key/64)%64:key%64;
            first=false;
            if(xs[t]>=v)return -5;
        }
        for(mask_t x=row[1];x;x&=x-1){
            xs[a]=__builtin_ctzll(x);
            for(mask_t y=row[2];y;y&=y-1){
                if(offset>=limit)return -6;
                xs[b]=__builtin_ctzll(y);
                int id=0;
                for(int j=0;j<k-1;j++)id=id*v+xs[j];
                dst[offset++]=uint32_t(id*v+q);
            }
        }
    }
    return used==n ? offset:-7;
}
