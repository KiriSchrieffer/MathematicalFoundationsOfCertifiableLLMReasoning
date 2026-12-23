// Challenge the strengthened sparse theorem. Two distinct checks: word-only
// surgery with arbitrary position deadlines, and an independent subset-language DP.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
using namespace std;
using Wide=__uint128_t;
using Big=uint64_t;
static map<string,Big> counter;
static int cuts(int m,int z){return __builtin_popcount(unsigned((z^(z>>1))&((1<<(m-1))-1)));}
static int wt(int z){return __builtin_popcount(unsigned(z));}
static void demand(bool b){if(!b)throw runtime_error("word upgrade failed");}
static void local(int m){
    const int M=(1<<m)-1;
    for(int z=0;z<=M;z++){
        // Q marks necessary zeros. The set of deleted marks can be arbitrary
        // (including non-realizable flags), provided at least one representative survives.
        for(int Q=M^z;Q;Q=(Q-1)&(M^z))for(int drop=(Q-1)&Q;drop;drop=(drop-1)&Q){
            int x=z,newQ=0;
            int left=0;
            for(int j=0;j<m;){
                if(z>>j&1){j++;continue;}
                int l=j;
                while(j<m&&!(z>>j&1))j++;
                int run=(1<<j)-(1<<l);
                int count=wt(drop&run);
                int start=l==0?j-count:l;
                x|=((1<<count)-1)<<start;
                int localGone=0;
                for(int at=l;at<j;at++)if((Q>>at)&1){
                    if((drop>>at)&1){left++;localGone++;continue;}
                    int fresh=at+(l==0?-localGone:count-localGone);
                    demand(fresh>=l&&fresh<j&&fresh>=at-left&&!(newQ>>fresh));
                    newQ|=1<<fresh;
                }
            }
            demand((z&x)==z&&wt(x)==wt(z)+wt(drop)&&cuts(m,x)<=max(1,cuts(m,z)));
            demand(!(x&newQ)&&wt(newQ)==wt(Q)-wt(drop));
            counter["arbitrary_mark_patterns"]++;
        }
    }
}
struct Audit{
    int m,all;
    vector<int> types,H,shape;
    array<Wide,128> language{};
    array<array<Wide,8>,128> better{};
    map<vector<int>,Wide> profile;
    int occ[128]={},busy[128]={};
    Audit(int size):m(size),all((1<<size)-1){
        for(int i=1;i<=all;i++)types.push_back(i);
        sort(types.begin(),types.end(),[](int x,int y){return wt(x)==wt(y)?x<y:wt(x)<wt(y);});
        for(int x=0;x<=all;x++)for(int y=0;y<=all;y++)if((x&y)==x&&cuts(m,y)<=max(1,cuts(m,x)))
           for(int d=0;d<=wt(y)-wt(x);d++)better[x][d]|=Wide(1)<<y;
        rec(0,m);
    }
    Wide eval(){
        // Directly try every choice of a final token. An accepted final token
        // cannot be in an obstacle wholly contained in the present prefix.
        for(int i=0;i<=all;i++)busy[i]=occ[i];
        for(int a=1;a<=all;a*=2)for(int i=0;i<=all;i++)if(i&a)busy[i]|=busy[i^a];
        language[0]=1;
        for(int i=1;i<=all;i++){
            Wide t=0;
            for(int p=i;p;p&=p-1){
                int b=p&-p;
                Wide before=language[i^b];
                t|=before;
                if(!(busy[i]&b))t|=before<<(1<<(wt(i)-1));
            }
            language[i]=t;
        }
        return language[all];
    }
    void rec(int a,int budget){
        auto f=profile.find(shape);
        if(f==profile.end()){
            // Rebuild the disjoint instance for the same list of support sizes.
            for(int e:H)occ[e]=0;
            int j=0;
            for(int d:shape){int s=((1<<d)-1)<<j;occ[s]=s;j+=d;}
            Wide target=eval();
            for(int i=0;i<=all;i++)occ[i]=0;
            for(int e:H)occ[e]=e;
            f=profile.emplace(shape,target).first;
        }
        counter["sparse_families"]++;
        Wide actual=eval();
        int tau=m;
        for(int z=0;z<=all;z++)if(wt(z)<tau&&busy[all^z]==0)tau=wt(z);
        int surplus=int(H.size())-tau;
        if(surplus>0)counter["overlap"]++;
        else demand(actual==f->second);
        for(int z=0;z<=all;z++)if((f->second>>z)&1){
            demand((actual>>z)&1);
            demand((actual&better[z][surplus])!=0);
            counter["literal_upgrade_witnesses"]++;
        }
        for(int k=a;k<(int)types.size();k++){
            int e=types[k],d=wt(e);if(d>budget)break;
            H.push_back(e);shape.push_back(d);occ[e]=e;
            rec(k+1,budget-d);
            H.pop_back();shape.pop_back();occ[e]=0;
        }
    }
};
int main(){
    for(int m=1;m<=12;m++)local(m);
    for(int m=1;m<=7;m++){Audit a(m);}
    cout<<"{\"summary\":{";int sep=0;
    for(auto &n:counter)cout<<(sep++?",":"")<<"\""<<n.first<<"\":"<<n.second;
    cout<<"}}\n";
}
