// Four-token shape controls. Reuse only the frozen F0's binary primitives,
// MXCSR guard and independently validated exponential evaluator.
#include "../exhaustive/strict.cpp"

namespace variable {
template<int Width,int Columns,int Batch,int Tile>
inline void ordered(const float* input,const float* matrix,float* out) {
    static_assert(Columns%(Tile*8)==0);
    for(int c=0;c<Columns;c+=8*Tile) {
        __m256 acc[Batch][Tile]={};
        for(int i=0;i<Width;++i) {
            __m256 weights[Tile];
            #pragma GCC unroll 8
            for(int j=0;j<Tile;++j) weights[j]=_mm256_loadu_ps(matrix+i*Columns+c+j*8);
            #pragma GCC unroll 2
            for(int b=0;b<Batch;++b) {
                const __m256 x=_mm256_set1_ps(input[b*Width+i]);
                #pragma GCC unroll 8
                for(int j=0;j<Tile;++j)
                    acc[b][j]=_mm256_add_ps(acc[b][j],_mm256_mul_ps(x,weights[j]));
            }
        }
        for(int b=0;b<Batch;++b) for(int j=0;j<Tile;++j)
            _mm256_storeu_ps(out+b*Columns+c+j*8,acc[b][j]);
    }
}

template<int v,int d>
inline void front(const float* E,const float* P,const float* Q,const float* K,
                  const float* Vmat,float *r,float *s,float *values) {
    alignas(32) float keys[4*v*d],query[d],vec[d];
    for(int i=0;i<4*v;i++) {
        for(int j=0;j<d;j++) vec[j]=E[(i%v)*d+j]+P[(i/v)*d+j];
        ordered<d,d,1,(d==32?4:8)>(vec,K,keys+i*d);
        ordered<d,d,1,(d==32?4:8)>(vec,Vmat,values+i*d);
        if(i>=3*v) std::memcpy(r+(i-3*v)*d,vec,sizeof(vec));
    }
    const float scale=std::sqrt(float(d));
    for(int q=0;q<v;q++) {
        ordered<d,d,1,(d==32?4:8)>(r+q*d,Q,query);
        for(int i=0;i<4*v;i++) {
            float score=0.f;
            for(int j=0;j<d;j++) score+=query[j]*keys[i*d+j];
            s[q*4*v+i]=score/scale;
        }
    }
}

template<int v,int d>
int traverse(const float *r,const float *s,const float *values,const float *lut,
             const float *O,const float *U,u64 *out,u64* ties){
    constexpr int n=3*v+1;
    u64 equal=0;
    for(int q=0;q<v;q++){
        const u64 bit=u64(1)<<q;
        const float *scores=s+4*v*q;
        for(int a=0;a<v;a++)for(int b=0;b<v;b++){
            int lead=3*v;
            float best=scores[3*v+q];
            if(scores[a]>best){best=scores[a];lead=a;}
            if(scores[v+b]>best){best=scores[v+b];lead=v+b;}
            int top=std::max(q,std::max(a,b));
            for(int c=0;c<v;c+=2) {
                alignas(32) float z[2*d],y[2*d],result[2*v];
                for(int lane=0;lane<2;lane++) {
                    int t=2*v+c+lane;
                    int peak=scores[t]>best?t:lead;
                    const float *row=lut+(q*n+peak)*n;
                    const int slots[]={a,v+b,t,3*v+q};
                    float weights[]={row[a],row[v+b],row[t],row[3*v]};
                    float D0=((weights[0]+weights[1])+weights[2])+weights[3];
                    if(!(D0>=1.f && D0<=4.f))return 5;
                    for(int i=0;i<4;i++) weights[i]/=D0;
                    for(int h=0;h<d;h+=8){
                        __m256 x=_mm256_setzero_ps();
                        #pragma GCC unroll 4
                        for(int i=0;i<4;i++){
                            const __m256 p=_mm256_set1_ps(weights[i]);
                            const __m256 zt=_mm256_loadu_ps(values+slots[i]*d+h);
                            x=_mm256_add_ps(x,_mm256_mul_ps(zt,p));
                        }
                        _mm256_store_ps(z+d*lane+h,x);
                    }
                }
                ordered<d,d,2,(d==32?4:8)>(z,O,y);
                for(int i=0;i<2*d;i+=8)
                    _mm256_store_ps(y+i,_mm256_add_ps(_mm256_load_ps(y+i),_mm256_loadu_ps(r+q*d+(i%d))));
                ordered<d,v,2,v/8>(y,U,result);
                for(int lane=0;lane<2;lane++) {
                    int target=std::max(top,c+lane);
                    float *scores_out=result+lane*v;
                    float wanted=scores_out[target];
                    scores_out[target]=-std::numeric_limits<float>::infinity();
                    __m256 runner=_mm256_load_ps(scores_out);
                    for(int j=8;j<v;j+=8) runner=_mm256_max_ps(runner,_mm256_load_ps(scores_out+j));
                    auto goal=_mm256_set1_ps(wanted);
                    if(_mm256_movemask_ps(_mm256_cmp_ps(runner,goal,_CMP_GE_OQ))) {
                        out[(a*v+b)*v+c+lane]|=bit;
                        if(!_mm256_movemask_ps(_mm256_cmp_ps(runner,goal,_CMP_GT_OQ)))++equal;
                    }
                }
            }
        }
    }
    *ties=equal;
    return 0;
}
}

#define SHAPES(CALL) if(d==128&&v==64){CALL(64,128);} else if(d!=32)return -1; \
    else if(v==64){CALL(64,32);} else if(v==48){CALL(48,32);} \
    else if(v==32){CALL(32,32);} else if(v==16){CALL(16,32);} else return -1;

API int width_front(int v,int d,const float *E,const float *P,const float *Q,const float *K,
                    const float *Vmat,float *r,float *s,float *a) {
    Round mode;
#define PRE(VV,DD) variable::front<VV,DD>(E,P,Q,K,Vmat,r,s,a)
    SHAPES(PRE)
    return mode.status();
}

API int width_weights(int v,const float *scores,float *out,u64* counts) {
    if(v<16||v>64||v%16)return 1;
    Round mode;
    Exponential exp;
    const int n=3*v+1;
    u64 used=0;
    for(int q=0;q<v;q++){
        auto row=scores+4*v*q;
        for(int m=0;m<n;m++) {
            float peak=row[m==3*v ? m+q : m];
            for(int t=0;t<n;t++){
                float val=row[t==3*v ? t+q : t];
                float weight=-1;
                if(peak>=row[3*v+q] && val<=peak) {
                    float z=val-peak;
                    if(!std::isfinite(z))return 3;
                    weight=exp.fast(z);
                    if(!(0<=weight&&weight<=1))return 4;
                    ++used;
                }
                out[(q*n+m)*n+t]=weight;
            }
        }
    }
    counts[0]=used;
    counts[1]=exp.fallback;
    return mode.status();
}

API int width_scan(int v,int d,const float *r,const float *s,const float *a,const float *lut,
                   const float *O,const float *U,u64 *out,u64 *ties){
    Round mode;
    int ret=-1;
#define GO(VV,DD) ret=variable::traverse<VV,DD>(r,s,a,lut,O,U,out,ties)
    SHAPES(GO)
    return ret?ret:mode.status();
}

API int width_ids(int v,const u64 *out,u32 *ids,int size){
    if(v<16 || v>64 || v%16 || size<0)return -1;
    int pos=0;
    for(int i=0;i<v*v*v;i++) {
        u64 bits=out[i];
        while(bits){
            if(pos>=size)return -2;
            ids[pos++]=i*v+__builtin_ctzll(bits);
            bits&=bits-1;
        }
    }
    return pos;
}
