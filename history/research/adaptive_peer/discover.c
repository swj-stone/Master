/* The V2 matrix reader handles strided dense arrays and canonical CSR.
   V4 itself is called unchanged before this optional exchange step. */
#include "../selective_peer/kernels.c"

typedef struct { int a, b; double value; } Edge;
enum { PROPOSED, CHECKED, PASSED, REPLACED, BOUNDED };

static uint64_t draw(uint64_t *seed) {
    uint64_t z=(*seed+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}

static void shuffle(int *a, int n, uint64_t *seed) {
    for (int i=n-1; i>0; --i) {
        int j=(int)(draw(seed)%(i+1));
        int v=a[i]; a[i]=a[j]; a[j]=v;
    }
}

/* A bit is the sign of a random row difference. Leave an independent
   seeded bit on ties, so two absent sparse entries never count as evidence. */
static inline void compare_at(double a, double b, uint64_t bit, uint64_t *key, int *seen) {
    if (a==b) return;
    *seen=1;
    if (a>b) *key|=bit;
    else *key&=~bit;
}

static void signatures(const Matrix *x, const int64_t *rows, int m, int p,
                       uint64_t *seed, uint64_t *key, int *seen) {
    int order[768];
    for (int j=0; j<p; ++j) key[j]=draw(seed);
    for (int i=0; i<m; ++i) order[i]=i;
    for (int t=0, pos=m; t<64; ++t) {
        if (pos+1>=m) { shuffle(order,m,seed); pos=0; }
        int64_t r=rows[order[pos++]];
        int64_t s=rows[order[pos++]];
        uint64_t bit=UINT64_C(1)<<t;
        if (!x->indptr) {
            for (int j=0; j<p; ++j)
                compare_at(dense_at(x,r,j),dense_at(x,s,j),bit,key+j,seen+j);
        } else {
            int64_t ir=start(x,r), er=start(x,r+1), is=start(x,s), es=start(x,s+1);
            while (ir<er || is<es) {
                int a=ir<er ? column(x,ir) : p, b=is<es ? column(x,is) : p;
                int j=a<b ? a : b;
                double left=a==j ? entry(x,ir++) : 0.;
                double right=b==j ? entry(x,is++) : 0.;
                compare_at(left,right,bit,key+j,seen+j);
            }
        }
    }
}

/* Eight sign-invariant bands with at most two earlier neighbors per band.
   Keep a single closest nomination per column. Order by integer Hamming
   distance, avoiding a sort of all p columns or a p by p matrix. */
static int candidates(int p, int limit, const uint64_t *key, const int *seen,
                      const unsigned char *inside, uint64_t *seed, int *next, int *mate,
                      Edge *edges, int *stats) {
    int buckets[8][128][2]={0}, head[17]={0};
    int first=(int)(draw(seed)%p);
    for (int i=0; i<p; ++i) {
        int j=(i+first)%p;
        if (!seen[j]) continue;
        int best=17, winner=-1;
        for (int t=0; t<8; ++t) {
            int byte=(int)((key[j]>>(8*t))&255);
            int *slot=buckets[t][byte<128 ? byte : 255-byte];
            for (int u=0; u<2 && slot[u]; ++u) {
                int k=slot[u]-1;
                if (inside[j] && inside[k]) continue;
                ++stats[PROPOSED];
                int h=__builtin_popcountll(key[j]^key[k]);
                if (h>32) h=64-h;
                if (h<best) { best=h; winner=k; }
            }
            slot[1]=slot[0];
            slot[0]=j+1;
        }
        if (winner<0) continue;
        mate[j]=winner;
        next[j]=head[best]; head[best]=j+1;
    }
    int n=0;
    for (int h=0; h<=16; ++h)
        for (int t=head[h]; t && n<limit; t=next[t-1])
            edges[n++]=(Edge){t-1,mate[t-1],0.};
    return n;
}

/* Permute identities within the selected and unselected pools. This keeps
   the proposal graph, sample size and exact evaluation budget fixed. */
static void randomize(Edge *edges, int n, int p, const int *seen,
                      const unsigned char *inside, uint64_t *seed, int *ids, int *map) {
    for (int group=0; group<2; ++group) {
        int size=0;
        for (int j=0; j<p; ++j)
            if (seen[j] && inside[j]==group) ids[size++]=j;
        shuffle(ids,size,seed);
        for (int j=0,k=0; j<p; ++j)
            if (seen[j] && inside[j]==group) map[j]=ids[k++];
    }
    for (int t=0; t<n; ++t) {
        edges[t].a=map[edges[t].a];
        edges[t].b=map[edges[t].b];
    }
}

/* Pack at most twice the verification budget. CSR is scanned only once
   here; an all-zero slot is never a candidate. */
static void gather(const Matrix *x, const int64_t *rows, int m, int p,
                   const Edge *edges, int n, int *slot, double *data) {
    memset(slot,0,p*sizeof(int));
    int count=0;
    for (int t=0; t<n; ++t) {
        int a=edges[t].a, b=edges[t].b;
        if (!slot[a]) slot[a]=++count;
        if (!slot[b]) slot[b]=++count;
    }
    if (x->indptr) {
        for (int i=0; i<m; ++i)
            for (int64_t t=start(x,rows[i]); t<start(x,rows[i]+1); ++t) {
                int q=slot[column(x,t)];
                if (q) data[(size_t)(q-1)*m+i]=entry(x,t);
            }
    } else {
        for (int j=0; j<p; ++j) if (slot[j])
            for (int i=0; i<m; ++i)
                data[(size_t)(slot[j]-1)*m+i]=dense_at(x,rows[i],j);
    }
}

/* Pair ridge gain J = (ga+gb-2*r*<u,v>)/(1-r^2).
   By Cauchy-Schwarz the surplus J-ga-gb is at most
   |r|*(ga+gb)/(1-|r|). Use the upper bound before testing direction. */
static double credit(const double *a, const double *b, int m, const double *y,
                     const double *sums, int classes, double noise, double cutoff, int *stats) {
    int c=classes ? classes : 1;
    double u[768], v[768];
    memset(u,0,c*sizeof(double)); memset(v,0,c*sizeof(double));
    double sa=0.,sb=0.,aa=0.,bb=0.,ab=0.;
    for (int i=0; i<m; ++i) {
        double x=a[i]-a[0], z=b[i]-b[0];
        sa+=x; sb+=z; aa+=x*x; bb+=z*z; ab+=x*z;
        int q=classes ? (int)y[i] : 0;
        double target=classes ? 1. : y[i];
        u[q]+=x*target; v[q]+=z*target;
    }
    aa-=sa*(sa/m); bb-=sb*(sb/m); ab-=sa*(sb/m);
    if (!(aa>0. && bb>0.)) return 0.;
    double diag=m+sqrt((double)m), scale=m/diag;
    double ax=sqrt(scale/aa), bx=sqrt(scale/bb);
    double r=(ab*ax)*bx, ar=fabs(r), ga=0., gb=0.;
    if (!(ar<1.)) return 0.;
    for (int q=0; q<c; ++q) {
        u[q]=(u[q]-sums[q]*(sa/m))*ax;
        v[q]=(v[q]-sums[q]*(sb/m))*bx;
        ga+=u[q]*u[q]; gb+=v[q]*v[q];
    }
    double weak=fmin(ga,gb);
    double bound=.5*ar*(ga+gb)/(1.-ar);
    if (bound<=noise || weak+bound<=cutoff+noise) { ++stats[BOUNDED]; return 0.; }
    double dot=0.;
    for (int q=0; q<c; ++q) dot+=u[q]*v[q];
    if (r*dot>=0.) return 0.;
    double extra=.5*(r*r*(ga+gb)-2.*r*dot)/(1.-r*r)-noise;
    return extra>0. && weak+extra>cutoff && isfinite(weak+extra) ? weak+extra : 0.;
}

static int descending(const void *a, const void *b) {
    const Edge *x=a, *y=b;
    if (x->value!=y->value) return x->value>y->value ? -1 : 1;
    return x->a-y->a;
}

/* Only replace weaker, unprotected incumbents. Accepted pairs enter as
   a block. Later exchanges cannot remove one of the pair's members. */
static void exchange(Edge *edges, int n, int p, int k, const double *score,
                     unsigned char *inside, int64_t *cols, int *stats) {
    qsort(edges,n,sizeof(Edge),descending);
    for (int t=0; t<n; ++t) {
        int a=edges[t].a, b=edges[t].b;
        if (inside[a]==2 || inside[b]==2) continue;
        int need=2-inside[a]-inside[b];
        if (!need) continue;
        int w=-1,z=-1;
        for (int l=0; l<k; ++l) {
            int j=(int)cols[l];
            if (inside[j]!=1 || j==a || j==b || score[j]>=edges[t].value) continue;
            if (w<0 || score[j]<score[w] || (score[j]==score[w] && j>w)) {
                z=w; w=j;
            } else if (z<0 || score[j]<score[z] || (score[j]==score[z] && j>z)) z=j;
        }
        if (w<0 || (need==2 && z<0)) continue;
        inside[w]=0;
        if (need==2) inside[z]=0;
        inside[a]=inside[b]=2;
    }
    for (int l=0; l<k; ++l) stats[REPLACED]+=inside[cols[l]]==0;
    for (int j=0,l=0; j<p; ++j) if (inside[j]) cols[l++]=j;
}

EXPORT int discover(const Matrix *x, const int64_t *rows, int m, int p, const double *y,
                    int classes, const double *sums, double energy, uint64_t seed, int control,
                    const double *score, int64_t *cols, int k, int *stats) {
    if (k<2 || k>=p || m<2 || energy<=0.) return 0;
    if (m>768 || classes>m) return -2;
    int limit=(int)ceil(sqrt((double)p)), result=-1;
    uint64_t *key=malloc((size_t)p*sizeof(uint64_t));
    int *scratch=calloc((size_t)3*p,sizeof(int));
    unsigned char *inside=calloc((size_t)p,1);
    Edge *edges=malloc((size_t)limit*sizeof(Edge));
    double *data=NULL;
    if (!key || !scratch || !inside || !edges) goto done;
    double cutoff=INFINITY;
    for (int j=0; j<k; ++j) {
        inside[cols[j]]=1;
        cutoff=fmin(cutoff,score[cols[j]]);
    }
    seed^=UINT64_C(0xba29364eaf41e5e7);
    signatures(x,rows,m,p,&seed,key,scratch);
    int *slot=scratch+p;
    int n=candidates(p,limit,key,scratch,inside,&seed,slot,slot+p,edges,stats);
    if (!n) { result=0; goto done; }
    if (control) randomize(edges,n,p,scratch,inside,&seed,slot,slot+p);
    data=calloc((size_t)2*n*m,sizeof(double));
    if (!data) goto done;
    gather(x,rows,m,p,edges,n,slot,data);
    double noise=m*energy/((m-1)*(m+sqrt((double)m)));
    stats[CHECKED]=n;
    for (int t=0; t<n; ++t) {
        int a=edges[t].a,b=edges[t].b;
        double value=credit(data+(size_t)(slot[a]-1)*m,data+(size_t)(slot[b]-1)*m,
                            m,y,sums,classes,noise,cutoff,stats);
        if (value>0.) edges[stats[PASSED]++]=(Edge){a,b,value};
    }
    if (stats[PASSED]) exchange(edges,stats[PASSED],p,k,score,inside,cols,stats);
    result=0;
done:
    free(key); free(scratch); free(inside); free(edges); free(data);
    return result;
}
