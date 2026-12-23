// Diagnostic union of achievable supports on a previously labelled short root.
// Strictly descending base-64 digits identify each nonempty set uniquely.
// No per-input truth in the position upper bound or in the certificate generator.
#include <algorithm>
#include <cstdint>
#include <vector>
using U=std::uint64_t;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

static inline int code(U h) {
    int v=0;
    while(h) {
        int j=63-__builtin_clzll(h);
        v=v*64+j;
        h^=U(1)<<j;
    }
    return v;
}

static inline bool blocked(U h, const U* singles_pairs) {
    for(U left=h;left;left&=left-1) {
        int a=__builtin_ctzll(left);
        if(!(singles_pairs[a]&h)) return false;
    }
    return true;
}

// One thread per process. The dense arrays are overwritten on the active alphabet.
// Rows: actual obstacle types, no individual access, no access with one cut,
// implied by reverse signs alone, nonpositive individuals with such signs.
API int induced(int m,int n,int count,const U* obstacles,const U* freq,const U* neg,U* out) {
    if(m<1||m>63||n<1||n>4||count<0||count>(1<<24))return 1;
    static unsigned char exact[1<<24];
    static U touch[1<<18];
    const U domain=(U(1)<<m)-1;
    std::fill(out,out+20,U(0));
    U active=0;
    for(int i=0;i<count;i++) {
        U h=obstacles[i];
        int j=__builtin_popcountll(h);
        if(!h||(h&~domain)||j>n||!freq[i])return 2;
        int index=code(h);
        if(exact[index])return 3;
        exact[index]=1;
        active|=h;
        ++out[j-1];
        if(blocked(h,neg))out[16+j-1]+=freq[i];
    }
    for(int a=0;a<m;a++) {
        if(neg[a]&~domain)return 4;
        for(U z=neg[a];z;z&=z-1) {
            U edge=(U(1)<<a)|(z&-z);
            if(!exact[code(edge)])return 5;
        }
    }
    auto step=[&](int key,int j,U h,U seen){
        if(exact[key])seen=h;
        if(j<4)touch[key]=seen;
        if(seen)++out[8+j-1];
        if(seen==h) {
            ++out[4+j-1];
            if(blocked(h,neg))++out[12+j-1];
        }
    };
    // Process vertices in increasing order. The first digit is always the largest.
    // For h, take the union of touch[h \ {i}] over all i, then include h if explicit.
    for(U a0=active;a0;a0&=a0-1){
        int a=__builtin_ctzll(a0);
        U A=U(1)<<a;
        step(a,1,A,0);
        if(n<2)continue;
        for(U b0=active&(A-1);b0;b0&=b0-1) {
            int b=__builtin_ctzll(b0),ab=64*a+b;
            U B=U(1)<<b;
            step(ab,2,A|B,touch[a]|touch[b]);
            if(n<3)continue;
            for(U c0=active&(B-1);c0;c0&=c0-1) {
                int c=__builtin_ctzll(c0),ac=64*a+c,bc=64*b+c,abc=64*ab+c;
                U C=U(1)<<c;
                step(abc,3,A|B|C,touch[ab]|touch[ac]|touch[bc]);
                if(n<4)continue;
                for(U d0=active&(C-1);d0;d0&=d0-1) {
                    int d=__builtin_ctzll(d0);
                    U D=U(1)<<d;
                    step(64*abc+d,4,A|B|C|D,
                         touch[abc]|touch[64*ab+d]|touch[64*ac+d]|touch[64*bc+d]);
                }
            }
        }
    }
    for(int i=0;i<count;i++)exact[code(obstacles[i])]=0;
    return 0;
}
