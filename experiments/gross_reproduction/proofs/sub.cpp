// Batch the ten direct/attention choices per QK choice. FP64, no fast-math.
// This kernel reproduces the authors' *candidate* rule, including its signed
// correction. Never publish these candidates as certified without the checker.
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
#include <chrono>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT void prove(int v,int k,double scale,const double *S,const double *err,
        const double *pos, const double *right, const double *wrong, const double *base,
        const double *extra, const double *constant, unsigned char *gaps,
        unsigned char *accepted, double *times) {
    using clock = std::chrono::steady_clock;
    const int G=v*v*k;
    const double neg=-std::numeric_limits<double>::infinity();
    std::vector<double> hi(v*v),lo(v*v),a(v),slope(v),expdiff(v*v),ratios(2*v*k);
    for(int q=0;q<v;++q){
        double L=neg,H=-neg;
        for(int t=0;t<v;++t){
            hi[q*v+t]=L=std::max(L,S[q*v+t]);
            lo[q*v+t]=H=std::min(H,S[q*v+t]);
        }
        // ratio of non-maximum to maximum position masses. q=m and q<m.
        for(int c=1;c<k;++c)for(int eq=0;eq<2;++eq){
            double r=eq, w=1-eq;
            for(int i=0;i<k-1;++i)
                (i<k-c-eq?r:w)+=pos[q*(k-1)+i];
            ratios[(eq*v+q)*k+c]=w/r;
        }
    }
    for(int stage=0;stage<=1;++stage){
        auto start=clock::now();
        if(stage){right+=v*v; wrong+=v;}
        const double *D=base+stage*5*v*v;
        const double *E=extra+stage*5*v;
        for(int m=0;m<v;++m){
            const double* R=right+m*v;
            double peak=neg;
            for(int j=0;j<v;++j) if(j!=m)peak=std::max(peak,R[j]);
            // Precompute lower endpoints. Upper endpoints are exceptional.
            if(m && peak>=wrong[0]) {
                // Upper endpoint can also be selected by the source.
                for(int q=0;q<=m;++q)for(int t=0;t<m;++t){
                    bool rev=!stage && peak>=wrong[t];
                    expdiff[q*v+t]=std::exp(((rev?lo:hi)[q*v+t]-S[q*v+m]+(rev?-err[q]:err[q]))/scale);
                }
            } else for(int q=0;q<=m;++q)for(int t=0;t<m;++t)
                expdiff[q*v+t]=std::exp((hi[q*v+t]-S[q*v+m]+err[q])/scale);
            for(int i=0;i<10;++i) if(stage && constant[m]<0) accepted[i*G+(m*v+m)*k]=1;
            if(m==0)continue;
            for(int c=1;c<k;++c){
                const int baseidx=m*k+c;
                const int stride=v*k;
                // Search all constant gaps, then verify one mixed-gap vector.
                for(int g=stage?0:m;g>=(stage?0:1);--g){
                    int qend=stage?m-1:m-g;
                    double avg=0;
                    int num=0, maxlow=0;
                    for(int i=0;i<(stage?10:1);++i){
                        avg=0; num=0; maxlow=0;
                        int id=i*G+baseidx;
                        if(stage)for(int q=0;q<=m;++q)
                            maxlow=std::max(maxlow,m-gaps[id+q*stride]);
                        double W=wrong[stage?maxlow:m-g];
                        for(int b=0;b<=qend+1;++b){
                            int q=b>qend?m:b;
                            int t=m-(stage?gaps[id+q*stride]:g);
                            if(stage && t>maxlow)maxlow=t;
                            if(t<0 || t>=m || (q!=m && q>t)){a[q]=-1;continue;}
                            double ratio=ratios[((q==m)*v+q)*k+c];
                            double factor=expdiff[q*v+t];
                            if(peak>=W){
                                if(stage)factor=std::exp((lo[q*v+t]-S[q*v+m]-err[q])/scale);
                                double r=q==m,w=1-r;
                                for(int j=0;j<k-1;++j)
                                    (j<k-c-(q==m)?r:w)+=pos[q*(k-1)+(k-2-j)];
                                ratio=w/r;
                            }
                            a[q]=1/(1+ratio*factor);
                            avg+=a[q]; ++num;
                        }
                        if(!num)continue;
                        avg/=num;
                        for(int f=stage?i:0;f<(stage?i+1:10);++f){
                            int u=f/2;
                            const double *line=D+(u*v+m)*v;
                            double mean=f%2?0:avg;
                            double mx=neg;
                            for(int j=0;j<v;++j)if(j!=m)
                                mx=std::max(mx,line[j]+mean*R[j]);
                            double intercept=mx+(1-mean)*W-mean*(peak-W);
                            for(int b=0;b<=qend+1;++b){
                                int q=b>qend?m:b;
                                if(a[q]<0)continue;
                                double z=intercept+E[u*v+q]+a[q]*(peak-W);
                                int at=f*G+baseidx+q*stride;
                                if(z<0){
                                    if(stage)accepted[at]=gaps[at];
                                    else gaps[at]=(unsigned char)g;
                                }
                            }
                        }
                    }
                }
            }
        }
        times[stage]=std::chrono::duration<double>(clock::now()-start).count();
    }
}
