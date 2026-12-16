/* V8 shares the native row scan, votes, width and residual ranking with V6. */
#include "../residual_peer/residual.c"

enum { MAX_ROWS=768 };

/* Keep both the initial columns and V6's proposal, without rerunning the scan.
   On a successful exchange refine() leaves its residual scores available. */
EXPORT int propose(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *sums,
                    const int64_t *peers, double energy,
                    double *scores, int64_t *cols, int *stats) {
    if (m<1 || m>384 || classes<0 || classes>m || p<=32) return -2;
    int c=classes ? classes : 1, status=-1;
    double *work=calloc((size_t)p*(3+c+H),sizeof(double));
    if (!work) return -1;
    if (scan(x,rows,m,p,target,classes,peers,work,cols)) goto done;
    double *scale=work+p, *rhs=scale+p, *scratch=rhs+(c+H)*(size_t)p;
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
    stats[3]=support(scores,scratch,p,k,cols);
    if (stats[3] && k>=3 && k<p && energy>0.) {
        memcpy(cols+p,cols,(size_t)k*sizeof(*cols));
        int error=refine(work,peers,p,m,c,k,energy,0,scores,scratch,cols+p,stats);
        if (error) { status=error; goto done; }
    }
    status=k;
done:
    free(work);
    return status;
}

typedef struct { int id, pos; double vote; } Candidate;

static int strongest(const void *x, const void *y) {
    const Candidate *a=x, *b=y;
    if (a->vote==b->vote) return a->id-b->id;
    return a->vote>b->vote ? -1 : 1;
}

static int ascending(const void *x, const void *y) {
    return (int)(*(const int64_t*)x-*(const int64_t*)y);
}

static double lookup(const Matrix *x, int64_t r, int j) {
    if (!x->indptr) return dense_at(x,r,j);
    int64_t lo=start(x,r), hi=start(x,r+1);
    while (lo<hi) {
        int64_t t=lo+(hi-lo)/2;
        int id=column(x,t);
        if (id==j) return entry(x,t);
        if (id<j) lo=t+1; else hi=t;
    }
    return 0.;
}

typedef struct {
    const Matrix *x;
    const int64_t *rows;
    int n, c, begin, end;
    double *residual;
} Fold;

static double inner(const double *a, const double *b, int lo, int hi) {
    double s=0.;
    for (int i=lo; i<hi; ++i) s+=a[i]*b[i];
    return s;
}

/* All shifts, means and scales are learned on the fitting side only.
   Subtract the first observation before accumulation for large offsets. */
static int standardize(const Fold *f, int j, double *v) {
    int lo=f->begin, hi=f->end;
    double origin=lookup(f->x,f->rows[lo],j), mean=0.;
    for (int i=0; i<f->n; ++i) {
        v[i]=lookup(f->x,f->rows[i],j)-origin;
        if (!isfinite(v[i])) return -1;
    }
    for (int i=lo; i<hi; ++i) mean+=v[i];
    mean/=(hi-lo);
    for (int i=0; i<f->n; ++i) v[i]-=mean;
    double ss=inner(v,v,lo,hi);
    if (!isfinite(ss)) return -1;
    if (ss==0.) {
        memset(v,0,(size_t)f->n*sizeof(*v));
        return 0;
    }
    double scale=sqrt((double)(hi-lo))/sqrt(ss);
    for (int i=0; i<f->n; ++i) v[i]*=scale;
    return 0;
}

/* Regress the centered response on the common anchors. The factorization
   has at most eight rows and is shared by all output components and swaps. */
static int fit(Fold *f, const int *anchor, int h, const double *y, int classes) {
    double z[H][MAX_ROWS], L[H][H]={{0.}};
    int lo=f->begin, hi=f->end, n=f->n;
    for (int a=0; a<h; ++a) {
        if (standardize(f,anchor[a],z[a])) return -2;
        for (int b=0; b<=a; ++b) {
            double v=inner(z[a],z[b],lo,hi);
            if (a==b) v+=sqrt((double)(hi-lo));
            for (int q=0; q<b; ++q) v-=L[a][q]*L[b][q];
            if (a==b && !(v>0.)) return -2;
            L[a][b]=a==b ? sqrt(v) : v/L[b][b];
        }
    }
    for (int t=0; t<f->c; ++t) {
        double *r=f->residual+t*n, b[H], mean=0.;
        for (int i=0; i<n; ++i) r[i]=classes ? (y[i]==t) : (y[i]-y[lo]);
        for (int i=lo; i<hi; ++i) mean+=r[i];
        mean/=(hi-lo);
        for (int i=0; i<n; ++i) r[i]-=mean;
        for (int a=0; a<h; ++a) {
            double v=inner(z[a],r,lo,hi);
            for (int q=0; q<a; ++q) v-=L[a][q]*b[q];
            b[a]=v/L[a][a];
        }
        for (int a=h-1; a>=0; --a) {
            for (int q=a+1; q<h; ++q) b[a]-=L[q][a]*b[q];
            b[a]/=L[a][a];
            for (int i=0; i<n; ++i) r[i]-=b[a]*z[a][i];
        }
    }
    return 0;
}

/* Held-out reduction in squared error for a one-column ridge correction.
   This is a predictive score, without any penalty on the validation rows. */
static double gain(const Fold *f, int j) {
    double z[MAX_ROWS];
    if (standardize(f,j,z)) return NAN;
    int lo=f->begin, hi=f->end, first=lo ? 0 : hi, last=lo ? lo : f->n;
    double denom=(hi-lo)+sqrt((double)(hi-lo));
    double sq=inner(z,z,first,last), improvement=0.;
    for (int t=0; t<f->c; ++t) {
        const double *r=f->residual+t*f->n;
        double b=inner(z,r,lo,hi)/denom;
        improvement+=b*(2.*inner(z,r,first,last)-b*sq);
    }
    return improvement;
}

EXPORT int validate_swaps(const Matrix *x, const int64_t *rows, int m, int n, int p,
                          const double *y, int classes, const int64_t *peers,
                          const double *scores, int64_t *cols, int k, int swaps) {
    if (n>MAX_ROWS || m<1 || n<=m || classes<0 || classes>n ||
        swaps<1 || swaps>k || swaps>p-k) return -2;
    int c=classes ? classes : 1, status=-1, h=0, anchor[H];
    Candidate *pairs=malloc(2*(size_t)swaps*sizeof(*pairs));
    double *res=malloc(2*(size_t)c*n*sizeof(double));
    if (!pairs || !res) goto done;
    status=-2;
    Candidate *add=pairs, *drop=pairs+swaps;
    int u=0, v=0;
    for (int a=0,b=0; a<k || b<k;) {
        if (a<k && b<k && cols[a]==cols[p+b]) {
            for (int t=0; t<H; ++t)
                if (cols[a]==peers[t]) anchor[h++]=(int)cols[a];
            ++a;
            ++b;
        } else if (b==k || (a<k && cols[a]<cols[p+b])) {
            if (v==swaps) goto done;
            drop[v++]=(Candidate){(int)cols[a],a,scores[cols[a]]};
            ++a;
        } else {
            if (u==swaps) goto done;
            add[u++]=(Candidate){(int)cols[p+b],b,scores[cols[p+b]]};
            ++b;
        }
    }
    if (u!=swaps || v!=swaps || !h) goto done;
    qsort(add,swaps,sizeof(*add),strongest);
    qsort(drop,swaps,sizeof(*drop),strongest);
    Fold a={x,rows,n,c,0,m,res}, b={x,rows,n,c,m,n,res+c*n};
    if (fit(&a,anchor,h,y,classes) || fit(&b,anchor,h,y,classes)) goto done;
    int accepted=0;
    for (int i=0; i<swaps; ++i) {
        Candidate old=drop[swaps-1-i];
        double in=gain(&a,add[i].id), out=gain(&a,old.id);
        if (!isfinite(in) || !isfinite(out)) goto done;
        if (in<=fmax(0.,out)) continue;
        in=gain(&b,add[i].id);
        out=gain(&b,old.id);
        if (!isfinite(in) || !isfinite(out)) goto done;
        if (in>fmax(0.,out)) {
            cols[old.pos]=add[i].id;
            ++accepted;
        }
    }
    if (accepted) qsort(cols,k,sizeof(*cols),ascending);
    status=accepted;
done:
    free(res);
    free(pairs);
    return status;
}
