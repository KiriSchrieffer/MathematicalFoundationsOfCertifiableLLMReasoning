// Extra restrictions for an exploratory outside-only experiment.
// Same integer kernel, only the allowed token intervals change.
#include "compare.cpp"

API int restrict_groups(const I **tables, const I* packed, int parents, const I *windows,
                        int length, I *out) {
    Data d(tables);
    Row rows[K];
    std::vector<Path> paths;
    for(int k=0; k<length; ++k) {
        const I *win=windows+7*k;
        if(win[0]<0 || win[0]>=parents) return 1;
        Group g(d,packed+7*win[0]);
        for(int i=0;i<3;i++){
            int used=0;
            for(int l=0;l<g.len[i];l++){
                int t=g.options[i][l];
                if(t>=win[1+i] && t<=win[4+i]){
                    g.options[i][used]=t;
                    g.types[i][used]=g.types[i][l];
                    used++;
                }
            }
            g.len[i]=used;
        }
        I* result=out+6*k;
        result[0]=result[1]=0;
        I lower[4][V];
        for(auto &line:lower) std::fill(line,line+V,INF);
        bool candidates[N]={};
        int start=g.pivots(candidates);
        for(int p=start;p<N;++p) {
            if(!candidates[p] || !g.make(d,p,rows,paths))continue;
            for(auto& path:paths)result[0]+=path.count;
            ++result[1];
            solve<1>(d,g,rows,paths,lower[0]);
            solve<2>(d,g,rows,paths,lower[1]);
            solve<3>(d,g,rows,paths,lower[2]);
            solve<4>(d,g,rows,paths,lower[3]);
        }
        for(int f=0; f<4;f++)result[f+2]=(*std::min_element(lower[f],lower[f]+V))>>(B-40);
    }
    return 0;
}
