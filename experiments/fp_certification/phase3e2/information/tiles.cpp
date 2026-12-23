// Emit precisely the unresolved directional terms on full, equal-size
// tiles in the K4,V64 test. This kernel has no output logit or F0 path.
#include <algorithm>
#include <cstdint>
#include <limits>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using I=int64_t;
using W=__int128;
constexpr int V=64;
constexpr I BIG=I(1)<<61;
static_assert((W(-9)>>1)==-5);
inline I low(I x,const I* pair){return I((W(x)*pair[x<0])>>44);}

API int blocks(int q,int a,int b,const I** t,const I* weights,int capacity,I* data,I* counts){
    if(q<0||q>=V||a<2||a>8||b<2||b>8||capacity<0)return -1;
    I G[4][V][V];
    int roots=0,dirty=0,out=0;
    const int width=7+a+b;
    for(int m=q;m<V;m++){
        for(int pos=0;pos<4;pos++)for(int u=pos==3?q:0;u<=(pos==3?q:m);u++){
            int s=pos*V+u;
            const I* hw=weights+2*(m*4*V+s);
            for(int j=0;j<V;j++){
                int first=(q*V+m)*V+j,second=(m*4*V+s)*V+j;
                G[pos][u][j]=low(low(t[0][first]-t[2][first],t[4]+2*pos)+
                                      t[1][second]-t[3][second],hw);
            }
        }
        for(int f=0;f<=3;f++){
            if((q==m)!=(f==3))continue;
            int fixed=f==3?0:f;
            int x=fixed==0?1:0, y=fixed==2?1:2;
            int nx=m+(q==m||x>f),ny=m+(q==m||y>f);
            if(nx<a||ny<b)continue;
            I rows[V][V],cols[V][V];
            for(int x0=0;x0+a<=nx;x0+=a){
                std::copy_n(G[x][x0],V,rows[x0]);
                for(int dx=1;dx<a;dx++)for(int j=0;j<V;j++)
                    rows[x0][j]=std::min(rows[x0][j],G[x][x0+dx][j]);
            }
            for(int y0=0;y0+b<=ny;y0+=b){
                std::copy_n(G[y][y0],V,cols[y0]);
                for(int dy=1;dy<b;dy++)for(int j=0;j<V;j++)
                    cols[y0][j]=std::min(cols[y0][j],G[y][y0+dy][j]);
            }
            for(int u=(f==3?0:m);u<=m;u++){
                for(int x0=0;x0+a<=nx;x0+=a)for(int y0=0;y0+b<=ny;y0+=b){
                    ++roots;
                    bool reject=false;
                    for(int j=0;j<V;j++)if(j!=m){
                        I base=G[3][q][j]+G[fixed][u][j];
                        if(base+rows[x0][j]+cols[y0][j]>=16)continue;
                        reject=true;
                        if(out<capacity){
                            I* dst=data+out*width;
                            dst[0]=roots-1;dst[1]=m;dst[2]=f;dst[3]=u;
                            dst[4]=x0;dst[5]=y0;dst[6]=j;
                            for(int i=0;i<a;i++)dst[7+i]=base+G[x][x0+i][j];
                            for(int i=0;i<b;i++)dst[7+a+i]=G[y][y0+i][j];
                        }
                        ++out;
                    }
                    dirty+=reject;
                }
            }
        }
    }
    counts[0]=roots;counts[1]=dirty;
    return out;
}
