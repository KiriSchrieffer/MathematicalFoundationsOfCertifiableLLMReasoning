// Complement verification. Does not use the generator's sort, active sets,
// witnesses for omitted outputs, segmentation labels, or row decomposition.
#include "scale.cpp"
#include "gate.hpp"
#include <numeric>

namespace sparse_check {
using namespace scale_check;
using M=uint64_t;
constexpr int W=64;
inline int count(M v){return __builtin_popcountll(v);}
inline int drop(M& v){
    int b=__builtin_ctzll(v);
    v-=M(1)<<b;
    return b;
}
inline M token(int t){return M(1)<<t;}
inline L smallest(M bits,const L* values){
    L low=unreachable;
    while(bits)low=std::min(low,values[drop(bits)]);
    return low;
}
struct Fields {L u[5][W][W];};
struct Context {
    const M* rows;
    int cursor=0;
    int length;
    L* counts;
    Context(const M* r,int n,L* result):rows(r),length(n),counts(result){}
    int block(int v,int m,int key,const L* base,const L* against,const Fields& forward,
              const Fields& reverse,int x,int y,M xs,M ys,const L* full){
        counts[0]+=count(xs)*count(ys);
        int first=cursor;
        M free[W];
        std::fill_n(free,W,ys);
        M labels=v==64 ? ~M(0):(token(v)-1);
        while(cursor<length){
            const M* a=rows+4*cursor;
            if((a[0]&0xffffffffu)!=M(key))break;
            M witness=a[0]>>32,sel_x=a[1],sel_y=a[2],pending=a[3];
            if(!sel_x || !sel_y || (sel_x&~xs) || (sel_y&~ys))return 20;
            for(M walk=sel_x;walk;){
                int i=drop(walk);
                if((free[i]&sel_y)!=sel_y)return 21;
                free[i]^=sel_y;
            }
            int area=count(sel_x)*count(sel_y);
            if(witness){
                if(witness>M(v)||witness==M(m+1)||pending)return 22;
                int j=int(witness-1);
                L margin=against[j]+smallest(sel_x,reverse.u[x][j])+smallest(sel_y,reverse.u[y][j]);
                if(margin<16)return 23;
                counts[1]+=area;
            }else{
                if(!pending||(pending&~labels)||(pending&token(m)))return 24;
                M cleared=labels&~(pending|token(m));
                while(cleared){
                    int j=drop(cleared);
                    L margin=base[j]+smallest(sel_x,forward.u[x][j])+smallest(sel_y,forward.u[y][j]);
                    if(margin<16)return 25;
                }
                counts[2]+=area;
                counts[3]++;
            }
            cursor++;
        }
        // All omitted inputs must pass the positive lower bounds. Check
        // the whole product when possible, else independently minimize
        // each row over exactly the remaining column set.
        for(int j=0;j<v;j++)if(j!=m){
            if(base[j]+full[j]>=16)continue;
            if(first==cursor)return 26;
            M left=xs;
            while(left){
                int i=drop(left);
                if(!free[i])continue;
                if(base[j]+forward.u[x][j][i]+smallest(free[i],forward.u[y][j])<16)return 27;
            }
        }
        return 0;
    }
};

VERIFY_EXPORT int replay_sparse(int k,int v,int q,const L** t,const L* weights,
                                 int n,const M* rows,L* counts) {
    if(k<3||k>5||v<2||v>64||q<0||q>=v||n<0||n>10000000)return 1;
    std::fill_n(counts,4,L(0));
    Context reader(rows,n,counts);
    Fields plus,minus;
#ifdef TOP_GATE
    M all_pass=gate(k,v,q,t,weights);
#endif
    for(int m=q;m<v;m++){
#ifdef TOP_GATE
        // A valid but redundant exceptional proof may have been supplied
        // even for a root we could have checked in aggregate.
        if((all_pass&token(m)) && (reader.cursor==n ||
             (rows[4*reader.cursor]&0xffffffffu)/20480!=uint64_t(m))){
            L ways=1;
            for(int i=0;i<k-1;i++)ways*=m+1;
            if(m!=q){
                L omit=1;
                for(int i=0;i<k-1;i++)omit*=m;
                ways-=omit;
            }
            counts[0]+=ways;
            continue;
        }
#endif
        const L *h=weights+2*m*k*v;
        for(int j=0;j<v;j++)if(j!=m){
            Terms normal{t,h,(q*v+m)*v+j,m*k*v*v+j,v};
#if defined(TRANSPOSE_V2)
            const L* opposite_terms[5]={t[5],t[6],t[2],t[3],t[4]};
            Terms opposite{opposite_terms,h,(q*v+m)*v+j,m*k*v*v+j,v};
#else
            Terms opposite{t,h,(q*v+j)*v+m,j*k*v*v+m,v};
#endif
            for(int i=0;i<k;i++)for(int s=0;s<v;s++){
                if(i==k-1 ? s!=q : s>m)continue;
                plus.u[i][j][s]=normal(i,s).joined;
                minus.u[i][j][s]=opposite(i,s).joined;
                if(plus.u[i][j][s]+minus.u[i][j][s]>0)return 2;
            }
        }
        for(int f=0;f<k;f++){
            if((q==m)!=(f==k-1))continue;
            // Partition by the first prefix occurrence exactly when q<m.
            M axes[4]{};
            for(int i=0;i<k-1;i++)for(int s=0;s<=m;s++){
                if(q==m || (i<f&&s<m)||(i==f&&s==m)||i>f)axes[i]|=token(s);
            }
            int x=-1,y=-1;
            for(int i=k-2;i>=0&&x==-1;i--){
                if(i==f && k>3)continue;
                if(y<0)y=i;else x=i;
            }
            if(x<0||y<0||!axes[x]||!axes[y])return 3;
            int extra[2]{},total=0;
            for(int i=0;i<k-1;i++)if(i!=x&&i!=y)extra[total++]=i;
            L full[W];
            for(int j=0;j<v;j++)if(j!=m)
                full[j]=smallest(axes[x],plus.u[x][j])+smallest(axes[y],plus.u[y][j]);
            for(M left=total?axes[extra[0]]:M(1);left;){
                int a=drop(left);
                for(M right=total>1?axes[extra[1]]:M(1);right;){
                    int b=drop(right);
                    L normal[W],against[W];
                    for(int j=0;j<v;j++)if(j!=m){
                        normal[j]=plus.u[k-1][j][q];
                        against[j]=minus.u[k-1][j][q];
                        for(int i=0;i<total;i++){
                            normal[j]+=plus.u[extra[i]][j][i?b:a];
                            against[j]+=minus.u[extra[i]][j][i?b:a];
                        }
                    }
                    int code=reader.block(v,m,4096*(5*m+f)+64*a+b,normal,against,plus,minus,
                                          x,y,axes[x],axes[y],full);
                    if(code)return code;
                }
            }
        }
    }
    if(reader.cursor!=n)return 4;
    L expected=1;
    for(int i=0;i<k-1;i++)expected*=v;
    if(counts[0]!=expected||counts[1]+counts[2]>expected)return 5;
    return 0;
}
} // namespace sparse_check
