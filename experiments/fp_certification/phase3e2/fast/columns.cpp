// Cheaper conservative projection by column. S1 normalization is unchanged.
#include "../scale/scale.cpp"
EXPORT int column_project(int k,int v,int d,const I* r,const I* u,const u64* vo_p,const u64* z_p,
                         int rr,int ru,int ro,int den,const char** coeff,
                         I* ca,I* cb) {
    if(!scale::shape(k,v)||v>64||k>5||d<2||d>128||rr<0||rr>127||ru<0||ru>127||ro<0||ro>276)
        return 1;
    int sa=298-44-rr-ru,sb=447-44-ro-ru;
    if(sa<0||sb<0||sa>=127||sb>=127||den<1||den>16384)return 2;
    Z co[263],tmp,sum,off;
    for(int i=0;i<7+2*d;i++){
        if(mpz_set_str(co[i],coeff[i],16)!=0 || mpz_sgn(co[i].z)<0)return 3;
        int p=(i==1||i==2)?rr+ru:(i==5||i==6)?ro+ru:i>=7?ru:0;
        if(p)mpz_mul_2exp(co[i],co[i],p);
    }
    if(mpz_odd_p(co[3].z))return 4;
    std::vector<W> vo(k*v*d),z(k*v*d);
    for(int i=0;i<k*v*d;i++){
        vo[i]=fromparts(vo_p+3*i);
        z[i]=fromparts(z_p+3*i);
        if(z[i]<0)return 5;
    }
    for(int j=0;j<v;j++){
        I w[128],h[128];
        mpz_fdiv_q_2exp(off,co[3],1);
        for(int i=0;i<d;i++){
            w[i]=u[i*v+j];h[i]=mag(w[i]);
            tmp.set(h[i]);
            mpz_addmul(off,tmp,co[7+i]);
            mpz_addmul(off,tmp,co[7+d+i]);
        }
        for(int q=0;q<v;q++){
            W p=0,x=0;
            for(int i=0;i<d;i++){
                W y=r[q*d+i];
                x+=(y<0?-y:y)*h[i];p+=y*w[i];
            }
            if(bits128(p<0?-p:p)>sa+52)return 6;
            I loss=ceil_product(x,x,co[1],co[2],off,den,tmp,sum);
            I* target=ca+(q*v+j)*3;
            target[0]=I(p>>sa);target[1]=I((-p)>>sa);target[2]=loss;
            if(mag(target[0])>128*Q||mag(target[1])>128*Q||loss<0||loss>Q)return 7;
        }
        for(int s=0;s<k*v;s++){
            W p=0,x=0;
            for(int i=0;i<d;i++){
                x+=z[s*d+i]*h[i];p+=vo[s*d+i]*w[i];
            }
            if(bits128(p<0?-p:p)>sb+52)return 8;
            I loss=ceil_product(x,x,co[5],co[6],nullptr,den,tmp,sum);
            I* target=cb+(s*v+j)*3;
            target[0]=I(p>>sb);target[1]=I((-p)>>sb);target[2]=loss;
            if(mag(target[0])>128*Q||mag(target[1])>128*Q||loss<0||loss>Q)return 9;
        }
    }
    return 0;
}
