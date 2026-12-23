// F4-only adapter for the trusted 4-64 input layout. A discovery pass marks
// all live (query, pivot, slot) table entries for exact exp preparation.
#include "../phase3d/compare.cpp"

API int f4_windows(const I **tables, const I *groups, int parents,
                   const I *windows, int length, int discover,
                   uint8_t *ready, I *out) {
    Data d(tables);
    Row rows[K];
    std::vector<Path> paths;
    for (int k=0; k<length; ++k) {
        const I *win=windows+7*k;
        if (win[0]<0 || win[0]>=parents) return 1;
        Group g(d,groups+7*win[0]);
        for (int i=0;i<3;i++) {
            int used=0;
            for (int l=0;l<g.len[i];l++) {
                int t=g.options[i][l];
                if (win[1+i]<=t && t<=win[4+i]) {
                    g.options[i][used]=t;
                    g.types[i][used]=g.types[i][l];
                    ++used;
                }
            }
            g.len[i]=used;
        }
        I *result=out+3*k;
        result[0]=result[1]=0;
        I lower[V];
        std::fill(lower,lower+V,INF);
        bool candidates[N]={};
        int start=g.pivots(candidates);
        for (int p=start; p<N; ++p) {
            if (!candidates[p] || !g.make(d,p,rows,paths)) continue;
            for (const auto &path: paths) result[0]+=path.count;
            ++result[1];
            for (int i=0;i<K;i++) {
                const Row &row=rows[i];
                for (int l=0;l<row.used;l++) {
                    const Edge &e=row.edges[l];
                    if (!e.live) continue;
                    for (int j=e.first; j!=-1; j=row.slots[j].next) {
                        int slot=i==K-1 ? N-1 : i*V+row.slots[j].token;
                        int index=(g.q*N+p)*N+slot;
                        if (discover) ready[index]=1;
                        else if (ready[index]!=2) return 2;
                    }
                }
            }
            if (!discover) solve<4>(d,g,rows,paths,lower);
        }
        result[2]=*std::min_element(lower,lower+V) >> (B-40);
    }
    return 0;
}
