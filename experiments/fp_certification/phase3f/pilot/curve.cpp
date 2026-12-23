// Two opposite recurrences, integer gains, endpoints cross-checked in Python.
// Compiled only for the five fixed shapes (m^n <= 2^114, multiplicity outside).
#include <algorithm>
#include <vector>
#include <cstdint>
using I=__int128;
struct State { I no=-1, yes=-1; };

static void publish(const std::vector<State>& a,int stride,int top,int bmax,
                    std::vector<I>& out,bool exact){
    I prev=-1;
    for(int b=0;b<=bmax;++b){
        for(int t=(exact?top:0);t<=top;t++){
            auto z=a[b*stride+t];
            prev=std::max(prev,std::max(z.no,z.yes));
        }
        out[b]=prev;
    }
}

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

API int bids(int m,int n,const uint8_t* slots,uint64_t* result){
    if(m<1||m>127||n<1||n>19||(m>63&&n>9))return 1;
    int k=0,cap=0;
    std::vector<int> demands;
    std::vector<I> weight;
    I last=0;
    for(int i=0;i<m;i++){
        if(slots[i]>1)return 2;
        k+=slots[i];
        if(!slots[i])demands.push_back(i);
        cap+=i && slots[i]!=slots[i-1];
        I prod=1;
        for(int t=0;t<n;t++)prod*=i+1;
        weight.push_back(prod-last);
        last=prod;
    }
    const int r=k+1;
    const int z=m-k+1;
    std::vector<I> left(cap+1),right(cap+1);
    {
        // Right to left. An admissible word may never use more 1s in a suffix than slots.
        std::vector<State> curr(r*(cap+1)),next(curr);
        curr[0]={0,0};
        int ready=0;
        for(int i=m-1;i>=0;i--){
            int prior=ready;
            ready+=slots[i];
            for(int b=0;b<=cap;b++){
                int j=b*r;
                for(int t=0;t<=ready;t++){
                    I a=t<=prior?curr[j+t].no:-1;
                    if(t<=prior&&b)a=std::max(a,curr[j+t-r].yes);
                    I y=-1;
                    if(t){
                        y=curr[j+t-1].yes;
                        if(b)y=std::max(y,curr[j+t-1-r].no);
                        if(y>=0)y+=weight[i];
                    }
                    next[j+t]={a,y};
                }
            }
            curr.swap(next);
        }
        publish(curr,r,k,cap,left,false);
    }
    {
        // Left to right. Match each zero to the earliest outstanding position requirement.
        // An exact match count of m-k is necessary. Surplus zeros are allowed.
        std::vector<State> curr(z*(cap+1)),next(curr);
        curr[0]={0,0};
        int ready=0;
        for(int i=0;i<m;i++){
            int prior=ready;
            ready+=1-slots[i];
            for(int b=0;b<=cap;b++){
                int j=b*z;
                for(int t=0;t<=ready;t++)next[j+t]={-1,-1};
                for(int t=0;t<=prior;t++){
                    I a=curr[j+t].no,y=curr[j+t].yes;
                    if(b){
                        a=std::max(a,curr[j+t-z].yes);
                        y=std::max(y,curr[j+t-z].no);
                    }
                    int pos=t+int(t<z-1&&demands[t]<=i);
                    next[j+pos].no=std::max(next[j+pos].no,a);
                    if(y>=0)next[j+t].yes=y+weight[i];
                }
            }
            curr.swap(next);
        }
        publish(curr,z,z-1,cap,right,true);
    }
    for(int i=0;i<m;i++){
        int j=std::min(i,cap);
        if(left[j]!=right[j]||left[j]<0||left[j]>last)return 3;
        result[2*i]=uint64_t(left[j]);
        result[2*i+1]=uint64_t(left[j]>>64);
    }
    return 0;
}
