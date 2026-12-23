// Compute a disjoint complement proof. A passing slice need not be serialized.
// Only thresholds, rank masks, and sparse inconclusive boxes are used here.
#include "local.hpp"
#include "gate.hpp"
#include <utility>

namespace certify {
constexpr int width=64;
using Mask=uint64_t;
constexpr I threshold=16;
inline Mask bit(int x){return Mask(1)<<x;}
inline Mask range(int n){return n==64?~Mask(0):bit(n)-1;}
inline int take(Mask& v){int x=__builtin_ctzll(v);v&=v-1;return x;}
inline int size(Mask v){return __builtin_popcountll(v);}

struct Stream {
    Mask *out;
    int limit;
    int used=0;
    I* tally;
    explicit Stream(Mask* begin,int capacity,I* counts):out(begin),limit(capacity),tally(counts){}
    inline void emit(int key,Mask a,Mask b,int rival,Mask unresolved) {
        int n=size(a)*size(b);
        tally[rival<0?2:1]+=n;
        tally[rival<0?4:3]++;
        if(used<limit){
            out[4*used]=Mask(key)|(Mask(rival+1)<<32);
            out[4*used+1]=a;
            out[4*used+2]=b;
            out[4*used+3]=unresolved;
        }
        ++used;
    }
};

struct Field{
    I x[5][width][width]; // i, rival, token
};
inline void init(Field& pos,Field& neg,int k,int v,int q,int m,const I **t,const I* h){
    for(int i=0;i<k;++i){
        Iv d={t[4][2*i],t[4][2*i+1]};
        for(int tok=(i==k-1?q:0);tok<=(i==k-1?q:m);++tok){
            int s=i*v+tok;
            const I* w=h+2*(m*k*v+s);
            Iv a={w[0],w[1]};
            for(int j=0;j<v;++j)if(j!=m){
                int u=(q*v+m)*v+j,o=(m*k*v+s)*v+j;
                pos.x[i][j][tok]=lower(lower(t[0][u]-t[2][u],d)+t[1][o]-t[3][o],a);
#if defined(TRANSPOSE_V2)
                neg.x[i][j][tok]=lower(lower(t[5][u]-t[2][u],d)+t[6][o]-t[3][o],a);
#else
                int r=(q*v+j)*v+m,l=(j*k*v+s)*v+m;
                neg.x[i][j][tok]=lower(lower(t[0][r]-t[2][r],d)+t[1][l]-t[3][l],a);
#endif
            }
        }
    }
}

struct Sorted {
    int row[width],col[width],na=0,nb=0;
    I low=0,high=0;
    Mask pool=0;
    const I* x=nullptr;
    const I* y=nullptr;
    bool ready=false;
    void reset(const I* left,const I* right,Mask a,Mask b) {
        x=left;y=right;pool=b;ready=false;
        I l=scale::BIG,h=-scale::BIG;
        na=nb=0;
        while(a){
            int i=take(a);row[na++]=i;
            l=min(l,x[i]);h=max(h,x[i]);
        }
        low=l;high=h;
        l=scale::BIG;h=-scale::BIG;
        while(b){
            int i=take(b);col[nb++]=i;
            l=min(l,y[i]);h=max(h,y[i]);
        }
        low+=l;high+=h;
    }
    void hits(I base,Mask* result){
        if(base+high<threshold || base+low>=threshold){
            Mask val=base+high<threshold?0:pool;
            for(int i=0;i<na;i++)result[row[i]]=val;
            return;
        }
        if(!ready){
            std::sort(row,row+na,[&](int a,int b){return x[a]<x[b];});
            std::sort(col,col+nb,[&](int a,int b){return y[a]>y[b];});
            ready=true;
        }
        Mask word=0;
        int z=0;
        for(int i=0;i<na;i++){
            I c=base+x[row[i]];
            while(z<nb && c+y[col[z]]>=threshold)word|=bit(col[z++]);
            result[row[i]]=word;
        }
    }
};

struct Slice {
    Sorted good[width],bad[width];
    Mask A,B;
    int m,v,key;
    I fixed[width],opposite[width];
    // Combine all rows with equal nonempty column sets.
    void compress(Mask* data,int rival,Mask active,Mask blocked[][width],Stream& stream){
        Mask live=A;
        while(live){
            int x=take(live);
            Mask y=data[x];
            if(!y)continue;
            Mask group=bit(x);
            for(Mask tail=live;tail;){
                int a=take(tail);
                if(data[a]==y){group|=bit(a);live^=bit(a);}
            }
            Mask undecided=0;
            if(rival<0){
                for(Mask w=active;w;){
                    int j=take(w);
                    for(Mask s=group;s;)if(blocked[j][take(s)]&y){undecided|=bit(j);break;}
                }
            }
            stream.emit(key,group,y,rival,undecided);
        }
    }

    int solve(Stream& stream) {
        auto tally=stream.tally;
        ++tally[5];
        int mass=size(A)*size(B);
        tally[0]+=mass;
        Mask active=0;
        for(int j=0;j<v;j++)if(j!=m && fixed[j]+good[j].low<threshold){
            if(opposite[j]+bad[j].low>=threshold){
                stream.emit(key,A,B,j,0);
                ++tally[7];
                return 0;
            }
            active|=bit(j);
        }
        if(!active){++tally[6];return 0;}
        tally[8]+=size(active);
        Mask not_pos[width]{},rejected[width]{},blocked[width][width],hit[width];
        for(Mask walk=active;walk;){
            int j=take(walk);
            good[j].hits(fixed[j],blocked[j]);
            for(Mask p=A;p;){
                int a=take(p);
                blocked[j][a]^=B;
                not_pos[a]|=blocked[j][a];
            }
            if(opposite[j]+bad[j].high<threshold)continue;
            bad[j].hits(opposite[j],hit);
            for(Mask p=A;p;){
                int a=take(p);
                if(hit[a]&~blocked[j][a])return -2;
                hit[a]&=~rejected[a];
                rejected[a]|=hit[a];
            }
            compress(hit,j,0,nullptr,stream);
        }
        for(Mask p=A;p;){
            int a=take(p);
            not_pos[a]&=~rejected[a];
        }
        compress(not_pos,-1,active,blocked,stream);
        return 0;
    }
};

EXPORT int propose(int k,int v,int q,const I** coeff,const I* weights,Mask* out,int capacity,I* counts){
    if(k<3||k>5||v<2||v>64||q<0||q>=v||capacity<0)return -1;
    std::fill_n(counts,9,I(0));
    Stream stream(out,capacity,counts);
    Field pos,neg;
    Slice sub;
#ifdef TOP_GATE
    Mask pass=gate(k,v,q,coeff,weights);
    counts[9]=counts[10]=0;
#endif
    for(int m=q;m<v;m++){
#ifdef TOP_GATE
        if(pass&bit(m)){
            I a=1,b=1;
            for(int i=1;i<k;i++){a*=m+1;b*=m;}
            I qty=a-(m==q?0:b);
            counts[0]+=qty;counts[9]+=qty;counts[10]++;
            continue;
        }
#endif
        init(pos,neg,k,v,q,m,coeff,weights);
        sub.m=m;sub.v=v;
        for(int f=(q==m?k-1:0);f<(q==m?k:k-1);f++){
            int axes[4],n=0;
            Mask options[4];
            for(int i=0;i<k-1;i++){
                options[i]=(f==k-1||i>f)?range(m+1):i==f?bit(m):range(m);
                if(i!=f || k==3)axes[n++]=i;
            }
            int a=axes[n-2],b=axes[n-1],extra[2]={0,0},ne=0;
            for(int i=0;i<k-1;i++)if(i!=a && i!=b)extra[ne++]=i;
            sub.A=options[a];sub.B=options[b];
            for(int j=0;j<v;j++)if(j!=m){
                sub.good[j].reset(pos.x[a][j],pos.x[b][j],sub.A,sub.B);
                sub.bad[j].reset(neg.x[a][j],neg.x[b][j],sub.A,sub.B);
            }
            for(Mask left=ne?options[extra[0]]:Mask(1);left;){
                int x=take(left);
                for(Mask right=ne==2?options[extra[1]]:Mask(1);right;){
                    int y=take(right);
                    sub.key=((m*5+f)*64+x)*64+y;
                    for(int j=0;j<v;j++)if(j!=m){
                        I l=pos.x[k-1][j][q],r=neg.x[k-1][j][q];
                        if(ne>=1){l+=pos.x[extra[0]][j][x];r+=neg.x[extra[0]][j][x];}
                        if(ne==2){l+=pos.x[extra[1]][j][y];r+=neg.x[extra[1]][j][y];}
                        sub.fixed[j]=l;sub.opposite[j]=r;
                    }
                    int code=sub.solve(stream);
                    if(code)return code;
                }
            }
        }
    }
    return stream.used;
}
} // namespace certify
