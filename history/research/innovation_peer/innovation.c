/* V4 selects S and K. Only a positive redundancy probe starts a new path. */
#include "../fused_peer/fused.c"

enum { ACTIVE, BUDGET, EXCHANGED, ANCHORS, UPDATES, NATIVE };
enum { OUTSIDE, INSIDE, PROTECTED, DROPPED, ADDED };
enum { LIMIT=8, PROBES=16, ROW_PROBES=64 };

static inline double read_at(const Matrix *x, int64_t row, int j) {
    if (!x->indptr) return dense_at(x,row,j);
    int64_t lo=start(x,row), hi=start(x,row+1);
    while (lo<hi) {
        int64_t mid=lo+(hi-lo)/2;
        int k=column(x,mid);
        if (k==j) return entry(x,mid);
        if (k<j) lo=mid+1;
        else hi=mid;
    }
    return 0.;
}

/* Use independent stratified samples of incumbents and rows. Fixed strides
   can mask all variation in a periodic signal. */
static int probe(const Matrix *x, const int64_t *rows, int m, const int64_t *cols,
                 int k, int lead, uint64_t seed) {
    int q=k-1<PROBES ? k-1 : PROBES;
    int r=m<ROW_PROBES ? m : ROW_PROBES;
    int id[PROBES+1], repeats=0;
    int64_t positions[ROW_PROBES], probes[PROBES];
    sample_rows(m,r,seed ^ UINT64_C(0x7d68dfe23b0a9cb1),positions);
    sample_rows(k-1,q,seed ^ UINT64_C(0x9372dfa3429f730b),probes);
    double first[PROBES+1], s[PROBES+1]={0.}, sq[PROBES+1]={0.}, dot[PROBES+1]={0.};
    id[0]=(int)cols[lead];
    for (int a=0; a<q; ++a) {
        int i=(int)probes[a];
        id[a+1]=(int)cols[i+(i>=lead)];
    }
    for (int t=0; t<r; ++t) {
        int64_t row=rows[positions[t]];
        double pivot=0.;
        for (int a=0; a<=q; ++a) {
            double v=read_at(x,row,id[a]);
            if (!t) first[a]=v;
            v-=first[a];
            if (!a) pivot=v;
            s[a]+=v;
            sq[a]+=v*v;
            dot[a]+=pivot*v;
        }
    }
    double ss=sq[0]-s[0]*(s[0]/r), total=0.;
    if (!(ss>0.)) return 0;
    for (int a=1; a<=q; ++a) {
        double var=sq[a]-s[a]*(s[a]/r);
        if (!(var>0.)) continue;
        double rho=(dot[a]-s[0]*(s[a]/r))/sqrt(ss)/sqrt(var);
        total+=rho*rho;
        repeats+=fabs(rho)>=.9;
    }
    return total>fmax(1.,q*.25) || repeats>=2;
}

/* One centered Gram column per iteration. A nonzero sparse offset can
   occur only in a column present on all sampled rows (V2 repair). */
static void gram_column(const Matrix *x, const int64_t *rows, int m, int p,
                        const double *s, const double *scale, const double *origin,
                        int pivot, double *restrict cross) {
    for (int i=0; i<m; ++i) {
        int64_t row=rows[i];
        double v=read_at(x,row,pivot)-origin[pivot];
        if (v==0.) continue;
        if (x->indptr) {
            int64_t end=start(x,row+1);
            for (int64_t t=start(x,row); t<end; ++t) {
                int j=column(x,t);
                cross[j]+=v*(entry(x,t)-origin[j]);
            }
        } else {
            const char *base=x->data+row*x->row_step;
            for (int j=0; j<p; ++j)
                cross[j]+=v*(value_at(base+j*x->col_step,x->item_size)-origin[j]);
        }
    }
    double mean=s[pivot]/m;
    for (int j=0; j<p; ++j)
        cross[j]=(cross[j]-mean*s[j])*scale[j]*scale[pivot];
}

/* Store the Schur diagonal and projected RHS for each remaining column.
   Each step removes just one rank-one term. No p-by-p Gram matrix. */
static int sequence(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *sums, double energy,
                    int64_t *cols, int k, int pivot, double *diag, int *stats) {
    int c=classes ? classes : 1, status=-1;
    int steps=k-1<LIMIT ? k-1 : LIMIT;
    int budget=k/2<LIMIT ? k/2 : LIMIT;
    if (p-k<budget) budget=p-k;
    double *work=calloc((size_t)(3+c+steps)*p,sizeof(double));
    unsigned char *state=calloc((size_t)p,1);
    if (!work || !state) goto done;
    status=-2;
    if (moments(x,rows,m,p,target,classes,sums,work,diag)) goto done;
    const double *scale=work+p;
    double *rhs=work+2*(size_t)p, *origin=rhs+c*(size_t)p, *history=origin+p;
    for (int t=0; t<k; ++t) state[cols[t]]=INSIDE;
    const double lambda=sqrt((double)m), D=m+lambda;
    const double cost=(1.+log1p((double)(p-k)/LIMIT))*m/((m-1)*D);
    for (int j=0; j<p; ++j) diag[j]=scale[j]>0. ? D : lambda;
    stats[ACTIVE]=1;
    stats[BUDGET]=budget;
    for (int t=0; t<steps; ++t) {
        stats[ANCHORS]+=state[pivot]==INSIDE;
        ++stats[UPDATES];
        state[pivot]=PROTECTED;
        double *col=history+(size_t)t*p;
        gram_column(x,rows,m,p,work,scale,origin,pivot,col);
        for (int a=0; a<t; ++a) {
            const double *prev=history+(size_t)a*p;
            double h=prev[pivot];
            for (int j=0; j<p; ++j) col[j]-=h*prev[j];
        }
        double inv=1./sqrt(diag[pivot]);
        for (int j=0; j<p; ++j) {
            col[j]*=inv;
            diag[j]=fmax(lambda,diag[j]-col[j]*col[j]);
        }
        for (int l=0; l<c; ++l) {
            double *b=rhs+(size_t)l*p;
            double h=b[pivot]*inv;
            energy-=h*h;
            for (int j=0; j<p; ++j) b[j]-=h*col[j];
        }
        if (!isfinite(energy)) goto done;
        double best=-1., weak=DBL_MAX;
        int next=-1, drop=-1;
        for (int j=0; j<p; ++j) {
            if (state[j]>INSIDE) continue;
            double gain=0.;
            for (int l=0; l<c; ++l) {
                double v=rhs[(size_t)l*p+j];
                gain+=v*v;
            }
            gain/=diag[j];
            if (!isfinite(gain)) goto done;
            if (gain>best) { next=j; best=gain; }
            if (state[j]==INSIDE && gain<=weak) { drop=j; weak=gain; }
        }
        double threshold=cost*fmax(0.,energy);
        if (best<=threshold || drop<0) break;
        if (state[next]==OUTSIDE) {
            if (best<=weak+threshold) break;
            state[drop]=DROPPED;
            state[next]=ADDED;
            if (++stats[EXCHANGED]==budget) break;
        }
        pivot=next;
    }
    if (stats[EXCHANGED]) {
        int n=0;
        for (int j=0; j<p; ++j)
            if (state[j]!=OUTSIDE && state[j]!=DROPPED) cols[n++]=j;
        if (n!=k) goto done;
    }
    status=0;
done:
    free(work);
    free(state);
    return status;
}

EXPORT int innovation(const Matrix *x, const int64_t *rows, int m, int p,
                      const double *target, int classes, const double *sums,
                      const int64_t *peers, double energy, uint64_t seed,
                      double *scores, int64_t *cols, int *stats) {
    if (m<1 || m>384 || classes<0 || classes>m || p<=32) return -2;
    int flags[2]={0};
    int k=fused(x,rows,m,p,target,classes,sums,peers,energy,0,scores,cols,flags);
    stats[NATIVE]=flags[1];
    if (k<3 || k==p || m<2 || !flags[1] || energy<=0.) return k;
    int lead=0;
    for (int i=1; i<k; ++i)
        if (scores[cols[i]]>scores[cols[lead]]) lead=i;
    if (!probe(x,rows,m,cols,k,lead,seed)) return k;
    int rc=sequence(x,rows,m,p,target,classes,sums,energy,cols,k,(int)cols[lead],scores,stats);
    return rc ? rc : k;
}
