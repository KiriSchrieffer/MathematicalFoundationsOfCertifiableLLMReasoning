// Independent direct extension of the read-only Phase 3C oracle.
// Reuse its MPFR exponent routine, rounding-mode guard and ordered projection.
// No code or table from strict.cpp enters this translation unit.
#include "../../phase3c/exhaustive.cpp"
constexpr int LENGTH=5, SLOTS=5*64, PIVOTS=4*64+1, PREFIXES=64*64*64*64;

API int pre5(const float *E,const float *P,const float *Q,const float *Key,const float *Value,
             float *r,float *scores,float *values,float *shifts) {
    Rounding guard;
    float key[SLOTS][D];
    for(int i=0;i<LENGTH;i++) for(int t=0;t<V;t++) {
        float row[D];
        for(int d=0;d<D;d++) row[d]=E[t*D+d]+P[i*D+d];
        project<D,D>(row,Key,key[i*V+t]);
        project<D,D>(row,Value,values+(i*V+t)*D);
        if(i+1==LENGTH) for(int d=0;d<D;d++) r[t*D+d]=row[d];
    }
    const float scale=std::sqrt(float(D));
    for(int q=0;q<V;q++) {
        float query[D];
        project<D,D>(r+q*D,Q,query);
        float *s=scores+q*SLOTS;
        for(int i=0;i<SLOTS;i++) {
            float acc=0;
            for(int d=0;d<D;d++) acc+=query[d]*key[i][d];
            s[i]=acc/scale;
        }
        const float last=s[4*V+q];
        for(int m=0;m<PIVOTS;m++) for(int t=0;t<PIVOTS;t++) {
            const float top=m==4*V ? last : s[m];
            const float val=t==4*V ? last : s[t];
            shifts[(q*PIVOTS+m)*PIVOTS+t]=(top>=last && val<=top) ? val-top : 1.f;
        }
    }
    return guard.status();
}

API int direct5(int q,const float *r,const float *scores,const float *values,
               const float *lut,const float *O,const float *U,uint8_t *status) {
    if(q<0||q>=V) return 7;
    Rounding guard;
    auto s=scores+q*SLOTS;
    for(int rank=0;rank<PREFIXES;rank++) {
        const int slots[LENGTH]={rank/(V*V*V), V+rank/(V*V)%V, 2*V+rank/V%V, 3*V+rank%V, 4*V+q};
        int target=0,peak=0;
        for(int t=0;t<LENGTH;t++) {
            if(s[slots[t]]>s[slots[peak]]) peak=t;
            if(slots[t]%V>target) target=slots[t]%V;
        }
        const float *table=lut+(q*PIVOTS+(peak==4 ? 4*V : slots[peak]))*PIVOTS;
        float h[LENGTH],den=0;
        for(int t=0;t<LENGTH;t++) {
            h[t]=table[t==4 ? 4*V : slots[t]];
            if(!(0<=h[t]&&h[t]<=1)) return 5;
            den+=h[t];
        }
        if(!(den>=1 && den<=LENGTH)) return 6;
        float z[D]={},y[D],logits[V];
        for(int t=0;t<LENGTH;t++) {
            float weight=h[t]/den;
            for(int d=0;d<D;d++) {
                const float part=weight*values[slots[t]*D+d];
                z[d]=z[d]+part;
            }
        }
        project<D,D>(z,O,y);
        for(int d=0;d<D;d++) y[d]+=r[q*D+d];
        project<D,V>(y,U,logits);
        // Phase 3C's first maximum and full tie test.
        int winner=0;
        bool tie=false;
        for(int j=1;j<V;j++) {
            if(logits[j]>logits[winner]) {winner=j;tie=false;}
            else if(logits[j]==logits[winner]) tie=true;
        }
        uint8_t flags=uint8_t((winner!=target) | (int(tie)<<1));
        if(tie && logits[target]==logits[winner]) flags|=4;
        status[rank]=flags;
    }
    return guard.status();
}
