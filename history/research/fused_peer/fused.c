/* Reuse V1's fused row scan and V3's adaptive-width certificate. The two
   source trees have private readers with the same names. */
#define value_at panel_value
#define index_at panel_index
#include "../fast_single/panel_votes.c"
#undef value_at
#undef index_at
#include "../bounded_peer/width.c"

enum { H=8 };

/* Small integer labels can be remapped in sorted order without sorting rows.
   Return zero for an unsupported encoding or a single observed class. */
EXPORT int compact_labels(double *target, int m, double *sums) {
    int counts[256]={0}, ids[256], classes=0;
    for (int i=0; i<m; ++i) {
        double v=target[i];
        if (!(v>=-1. && v<=254.) || v!=(int)v) return 0;
        ++counts[1+(int)v];
    }
    for (int j=0; j<256; ++j) {
        if (!counts[j]) continue;
        ids[j]=classes;
        sums[classes++]=counts[j];
    }
    if (classes<2) return 0;
    for (int i=0; i<m; ++i) target[i]=ids[1+(int)target[i]];
    return classes;
}

/* Repaired constant columns have zero scale and their products are ignored.
   Nonconstant shifted columns require products computed in shifted coordinates. */
static int scan(const Matrix *x, const int64_t *rows, int m, int p,
                const double *target, int classes, const int64_t *peers,
                double *work, int64_t *ids) {
    if (!x->indptr)
        return dense_moments(x->data,x->row_step,x->col_step,x->item_size,rows,m,p,
                             target,classes,peers,H,work);
    int status=sparse_moments(x->data,x->item_size,x->indices,x->index_size,x->indptr,
                              x->ptr_size,rows,m,p,target,classes,peers,H,work);
    if (status) return status;
    double *cross=work+(2+(classes ? classes : 1))*(size_t)p;
    double *origin=cross+H*(size_t)p;
    repair_offsets(x,rows,m,p,target,classes,work,origin);
    for (int64_t pos=start(x,rows[0]); pos<start(x,rows[0]+1); ++pos) {
        int j=column(x,pos);
        if (origin[j]!=0. && work[p+j]>0.) {
            for (int t=0; t<p; ++t) ids[t]=t;
            memset(cross,0,H*(size_t)p*sizeof(double));
            return products(x,rows,m,p,peers,H,ids,p,origin,cross);
        }
    }
    return 0;
}

/* Return mean conditional gain without the marginal cap. Preserve V3's
   order of accumulation even when the candidate belongs to the panel. */
static double peer_mean(const double *work, const int64_t *peers, int j, double g,
                        int p, int m, int c) {
    const double *scale=work+p, *rhs=scale+p, *cross=rhs+c*(size_t)p;
    double penalty=sqrt((double)m), diag=m+penalty, total=0.;
    int count=0;
    for (int a=0; a<H; ++a) {
        int k=(int)peers[a];
        if (j==k) continue;
        ++count;
        if (!scale[k]) { total+=g; continue; }
        double dot=(cross[a*(size_t)p+j]-work[j]*(work[k]/m))*scale[j]*scale[k];
        double proj=dot/diag, norm=0.;
        for (int t=0; t<c; ++t) {
            const double *b=rhs+t*(size_t)p;
            double v=b[j]-proj*b[k];
            norm+=v*v;
        }
        total+=norm/fmax(penalty,diag-dot*proj);
    }
    return total/count;
}

/* Three-way partition. After a bounded number of passes let NumPy handle
   pathological pivots. Select tied columns in increasing input order. */
static int support(const double *scores, double *scratch, int p, int k, int64_t *cols) {
    if (k==p) {
        for (int i=0; i<p; ++i) cols[i]=i;
        return 1;
    }
    memcpy(scratch,scores,p*sizeof(double));
    int left=0, right=p;
    for (int pass=0; pass<32; ++pass) {
        double pivot=scratch[left+(right-left)/2];
        int a=left, b=right, i=left;
        while (i<b) {
            double v=scratch[i];
            if (v>pivot) { scratch[i++]=scratch[a]; scratch[a++]=v; }
            else if (v<pivot) { scratch[i]=scratch[--b]; scratch[b]=v; }
            else ++i;
        }
        if (k<=a) right=a;
        else if (k>b) left=b;
        else {
            int tie=k-a, n=0;
            for (int j=0; j<p; ++j) {
                if (scores[j]>pivot) cols[n++]=j;
                else if (scores[j]==pivot && tie>0) { cols[n++]=j; --tie; }
            }
            return n==k;
        }
    }
    return 0;
}

/* The optional contrast arm restores part of a positive peer excess. Width
   is always fixed by the original capped votes before this reranking. */
EXPORT int fused(const Matrix *x, const int64_t *rows, int m, int p,
                 const double *target, int classes, const double *sums,
                 const int64_t *peers, double energy, int contrast,
                 double *scores, int64_t *cols, int *stats) {
    int c=classes ? classes : 1, status=-1, used=0, tail=p, positive=0;
    double *work=calloc((size_t)p*(3+c+H),sizeof(double));
    if (!work) return -1;
    if (scan(x,rows,m,p,target,classes,peers,work,cols)) goto done;
    double *scale=work+p, *rhs=scale+p, *bonus=rhs+(c+H)*(size_t)p;
    const double diag=m+sqrt((double)m);
    const double b=m>1 ? m*energy/((m-1)*diag) : 0.;
    const double noise=32.*m*DBL_EPSILON, floor=noise*noise*fmax(1.,energy);
    double sum=0., sq=0.;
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
        if (scores[j]>0.) {
            ++positive;
            double w=weight(g,b);
            sum+=w;
            sq+=w*w;
        }
    }
    /* Spend the V3 tail budget equally across positive columns. The
       proposal requires no histogram and cannot authorize a skip by itself. */
    double cutoff=sum>0. ? 0.10*sq/(sum*positive) : 0.;
    double max_tail=0.;
    long double u=0., v=0.;
    for (int j=0; j<p; ++j) {
        double g=scores[j];
        bonus[j]=0.;
        if (scale[j]==0. || (!contrast && g==0.)) continue;
        if (!contrast && weight(g,b)<=cutoff) {
            double w=weight(g,b);
            u+=w;
            v+=(long double)w*w;
            max_tail=fmax(max_tail,g);
            cols[--tail]=j;
            continue;
        }
        double d=peer_mean(work,peers,j,g,p,m,c);
        if (!isfinite(d)) goto done;
        scores[j]=fmin(g,d);
        if (contrast && d>g) bonus[j]=(d-g)*((d-g)/d);
        cols[used++]=j;
    }
    int k=0, ignored;
    if (tail<p) {
        int info[7]={0};
        k=certify(scores,cols,used,b,floor,u,v,max_tail,p,info);
        if (k) stats[0]=p-tail;
        else {
            for (int i=tail; i<p; ++i) {
                int j=(int)cols[i];
                double d=peer_mean(work,peers,j,scores[j],p,m,c);
                if (!isfinite(d)) goto done;
                scores[j]=fmin(scores[j],d);
            }
        }
    }
    if (!k) k=choose_width(scores,p,floor,b,0,&ignored);
    if (k<1) goto done;
    if (contrast && k<p)
        for (int j=0; j<p; ++j) scores[j]+=bonus[j];
    stats[1]=support(scores,work,p,k,cols);
    status=k;
done:
    free(work);
    return status;
}
