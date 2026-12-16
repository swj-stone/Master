/* V9 keeps the original sampled votes and width. Probe the highest scoring
   incumbents before considering a broad V6 residual reranking. */
#include "../residual_peer/residual.c"

enum { PROBED, ANCHOR_COUNT, CAP, CHANGES, ADAPTIVE, NATIVE };
typedef struct { double gain; int j; } Option;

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

static int descending(const void *x, const void *y) {
    const Option *a=x, *b=y;
    if (a->gain==b->gain) return a->j-b->j;
    return a->gain>b->gain ? -1 : 1;
}

/* At most H=8 sorted leaders, with lower IDs first on ties. */
static int leaders(const Matrix *x, const int64_t *rows, int m, int p,
                   const double *work, const double *origin, const double *score,
                   const int64_t *cols, int k, double rho, int64_t *ids, double *w) {
    int top[H], used=0, kept=0;
    for (int i=0; i<k; ++i) {
        int j=(int)cols[i], a=used;
        if (!work[p+j] || (a==H && score[j]<=score[top[H-1]])) continue;
        while (a && score[j]>score[top[a-1]]) {
            if (a<H) top[a]=top[a-1];
            --a;
        }
        top[a]=j;
        if (used<H) ++used;
    }
    if (used<3) return 0;
    double first[384], sample[384];
    for (int a=0; a<used; ++a) {
        int j=top[a];
        double shift=x->indptr ? origin[j] : dense_at(x,rows[0],j);
        double mean=work[j]/m, scale=work[p+j], dot=0.;
        for (int t=0; t<m; ++t) {
            sample[t]=(read_at(x,rows[t],j)-shift-mean)*scale;
            if (a) dot+=first[t]*sample[t];
        }
        if (!a) memcpy(first,sample,(size_t)m*sizeof(double));
        if (a && fabs(dot)<rho*m) continue;
        ids[kept++]=j;
        double sign=dot<0. ? -1. : 1.;
        for (int t=0; t<m; ++t) w[t]+=sign*sample[t];
    }
    if (kept<3) return 0;
    double sum=0., norm=0.;
    for (int t=0; t<m; ++t) sum+=w[t];
    for (int t=0; t<m; ++t) {
        w[t]-=sum/m;
        norm+=w[t]*w[t];
    }
    if (!(norm>0.) || !isfinite(norm)) return -2;
    double factor=sqrt(m/norm);
    for (int t=0; t<m; ++t) w[t]*=factor;
    return kept;
}

/* One cross-product vector against a pooled, unit-variance direction.
   Center using the same origin and moments as the V6 scan. */
static void projection(const Matrix *x, const int64_t *rows, int m, int p,
                       const double *work, const double *origin,
                       const double *w, double *restrict dot) {
    const char *first=x->indptr ? NULL : x->data+rows[0]*x->row_step;
    double sum=0.;
    memset(dot,0,(size_t)p*sizeof(double));
    for (int t=0; t<m; ++t) {
        int64_t row=rows[t];
        sum+=w[t];
        if (x->indptr) {
            int64_t end=start(x,row+1);
            for (int64_t a=start(x,row); a<end; ++a) {
                int j=column(x,a);
                dot[j]+=w[t]*(entry(x,a)-origin[j]);
            }
        } else {
            const char *base=x->data+row*x->row_step;
            for (int j=0; j<p; ++j) {
                ptrdiff_t step=j*x->col_step;
                dot[j]+=w[t]*(value_at(base+step,x->item_size)-value_at(first+step,x->item_size));
            }
        }
    }
    for (int j=0; j<p; ++j) dot[j]=(dot[j]-work[j]*(sum/m))*work[p+j];
}

/* Exact maximum of a separable fixed-width objective. The accepted pairs
   form a prefix: incoming gains decrease and displaced gains increase. */
static int exchange(int m, int p, const double *target, int classes, const double *sums,
                    const double *rhs, const double *w, const double *dot,
                    int lead, double rho, double penalty, int64_t *cols, int k, int *stats) {
    int c=classes ? classes : 1;
    double beta[384]={0.}, D=m+sqrt((double)m), sum=0., loss=0.;
    for (int i=0; i<m; ++i) {
        sum+=w[i];
        if (classes) beta[(int)target[i]]+=w[i];
        else beta[0]+=w[i]*target[i];
    }
    for (int t=0; t<c; ++t) {
        beta[t]=(beta[t]-sum*(sums[t]/m))/D;
        for (int i=0; i<m; ++i) {
            double y=classes ? (target[i]==t) : target[i];
            double e=y-sums[t]/m-w[i]*beta[t];
            loss+=e*e;
        }
    }
    const double fee=(1.+penalty*log1p((double)(p-k)))*m*loss/((m-1)*D);
    if (!isfinite(fee)) return -2;
    Option *items=malloc((size_t)p*sizeof(Option));
    unsigned char *selected=calloc((size_t)p,1);
    if (!items || !selected) {free(items); free(selected); return -1;}
    Option *drop=items, *add=items+k;
    int a=0, d=0, status=-2;
    for (int i=0; i<k; ++i) selected[cols[i]]=1;
    for (int j=0; j<p; ++j) {
        if (selected[j] && (j==lead || fabs(dot[j])<rho*m)) continue;
        double g=0.;
        for (int t=0; t<c; ++t) {
            double r=rhs[t*(size_t)p+j]-dot[j]*beta[t];
            g+=r*r;
        }
        g/=D;
        if (!isfinite(g)) goto done;
        if (selected[j]) drop[d++]=(Option){g,j};
        else if (g>fee) add[a++]=(Option){g,j};
    }
    int cap=k/2;
    if (cap>d) cap=d;
    if (cap>p-k) cap=p-k;
    stats[CAP]=cap;
    if (a && cap) {
        qsort(add,a,sizeof(Option),descending);
        qsort(drop,d,sizeof(Option),descending);
        for (int i=0; i<a && i<cap; ++i) {
            if (!(add[i].gain>drop[d-1-i].gain+fee)) break;
            selected[add[i].j]=1;
            selected[drop[d-1-i].j]=0;
            ++stats[CHANGES];
        }
        if (stats[CHANGES]) {
            int n=0;
            for (int j=0; j<p; ++j) if (selected[j]) cols[n++]=j;
            if (n!=k) goto done;
        }
    }
    status=0;
done:
    free(items);
    free(selected);
    return status;
}

EXPORT int consensus(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *sums,
                    const int64_t *peers, double energy, double rho, double penalty,
                    double *scores, int64_t *cols, int *stats, int64_t *ids) {
    if (m<1 || m>384 || classes<0 || classes>m || p<=32) return -2;
    int c=classes ? classes : 1, status=-1;
    double *work=calloc((size_t)p*(4+c+H),sizeof(double));
    if (!work) return -1;
    if (scan(x,rows,m,p,target,classes,peers,work,cols)) goto done;
    double *scale=work+p, *rhs=scale+p, *origin=rhs+(c+H)*(size_t)p, *scratch=origin+p;
    const double diag=m+sqrt((double)m), b=m>1 ? m*energy/((m-1)*diag) : 0.;
    const double noise=32.*m*DBL_EPSILON, floor=noise*noise*fmax(1.,energy);
    status=-2;
    for (int j=0; j<p; ++j) {
        double mean=work[j]/m, ss=scale[j]-work[j]*mean;
        if (!isfinite(ss)) goto done;
        scale[j]=ss>0. ? sqrt(m/ss) : 0.;
        double norm=0.;
        for (int t=0; t<c; ++t) {
            double *a=rhs+t*(size_t)p;
            a[j]=(a[j]-sums[t]*mean)*scale[j];
            norm+=a[j]*a[j];
        }
        if (!isfinite(norm)) goto done;
        double g=norm/diag;
        scores[j]=g>floor && energy>0. ? g : 0.;
    }
    /* Complete the votes rather than pruning outsiders. A column below
       the initial cutoff may still be useful after projection. */
    for (int j=0; j<p; ++j) if (scores[j]>0.) {
        double d=peer_mean(work,peers,j,scores[j],p,m,c);
        if (!isfinite(d)) goto done;
        scores[j]=fmin(scores[j],d);
    }
    int ignored, k=choose_width(scores,p,floor,b,0,&ignored);
    if (k<1) goto done;
    stats[NATIVE]=support(scores,scratch,p,k,cols);
    if (stats[NATIVE] && k>=3 && k<p && m>1 && energy>0.) {
        double w[384]={0.};
        stats[PROBED]=1;
        int n=leaders(x,rows,m,p,work,origin,scores,cols,k,rho,ids,w);
        if (n<0) goto done;
        if (n) {
            stats[ADAPTIVE]=1;
            stats[ANCHOR_COUNT]=n;
            projection(x,rows,m,p,work,origin,w,scratch);
            int rc=exchange(m,p,target,classes,sums,rhs,w,scratch,(int)ids[0],
                            rho,penalty,cols,k,stats);
            if (rc) {status=rc; goto done;}
        } else {
            int prior[3]={0};
            int rc=refine(work,peers,p,m,c,k,energy,0,scores,scratch,cols,prior);
            if (rc) {status=rc; goto done;}
            if (prior[ACTIVATED]) {
                stats[CAP]=prior[BUDGET];
                stats[CHANGES]=prior[EXCHANGED];
                /* Only originally selected, nonconstant peer columns are
                   protected. Recover these from their protected rank. */
                for (int i=0; i<H; ++i) {
                    int j=(int)peers[i];
                    if (scale[j] && scores[j]==DBL_MAX) ids[stats[ANCHOR_COUNT]++]=j;
                }
            }
        }
    }
    status=k;
done:
    free(work);
    return status;
}
