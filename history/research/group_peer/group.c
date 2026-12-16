/* Two nested deletion tests. No k-by-k matrix is formed. */
#include "../selective_peer/kernels.c"

static double frob(const double *a,const double *b,size_t size) {
    double sum=0.;
    for (size_t i=0; i<size; ++i) sum+=a[i]*b[i];
    return sum;
}

/* Stage 0 accumulates centered cross-products on discovery rows. Stage 1
   applies the resulting directions to a separate set of training rows. */
typedef struct {
    double offset, sum, square;
    int group;
} Feature;

static double sparse_at(const Matrix *x,int64_t row,int j) {
    int64_t lo=start(x,row),hi=start(x,row+1);
    while (lo<hi) {
        int64_t mid=lo+(hi-lo)/2;
        if (column(x,mid)<j) lo=mid+1;
        else hi=mid;
    }
    return lo<start(x,row+1) && column(x,lo)==j ? entry(x,lo) : 0.;
}

static inline void visit_group(Feature *f, double *v, int c, double x, int fitting,
                               double y, int classes, double *out) {
    x-=f->offset;
    if (fitting) {
        f->sum+=x;
        f->square+=x*x;
        if (classes) v[(int)y]+=x;
        else v[0]+=x*y;
    } else {
        out+=(size_t)f->group*c;
        for (int a=0; a<c; ++a) out[a]+=x*v[a];
    }
}

/* ids is [retained, stronger part of tail, weakest part of tail].
   Labels represented as consecutive integer codes or scaled regression y.
   Return 0 on success, 1 on degenerate targets (restore), -1/-2 on errors.
   Output is the *incremental* SSE reduction from each of the last two
   directions in a nested, joint least-squares fit, normalized by total SSE. */
EXPORT int gains(const Matrix *x,const int64_t *rows,int m,int l,int p,
                 const double *target,int classes,const int64_t *ids,int k,int r,int w,
                 double *gain) {
    if (m!=384 || l<1 || l>384 || k<=r || r<1 || k>p || w<0 || w>=k-r ||
        classes<0 || classes>m+l) return -2;
    const int c=classes ? classes : 1;
    size_t len=(size_t)c*l;
    int status=-1;
    int *map=x->indptr ? calloc(p,sizeof(int)) : NULL;
    Feature *f=calloc(k,sizeof(Feature));
    double *coef=calloc((size_t)c*k,sizeof(double));
    double *buf=calloc(4*len,sizeof(double));
    if ((!map && x->indptr) || !f || !coef || !buf) goto done;
    status=-2;
    for (int j=0; j<k; ++j) {
        if (ids[j]<0 || ids[j]>=p) goto done;
        f[j].group=j<r ? 0 : (j<k-w ? 1 : 2);
        if (map) map[ids[j]]=j+1;
        else f[j].offset=dense_at(x,rows[0],(int)ids[j]);
    }
    double sums[768]={0.};
    for (int i=0; i<m+l; ++i) {
        if (i==m) {
            for (int j=0; j<k; ++j) {
                double mu=f[j].sum/m, ss=f[j].square-mu*f[j].sum;
                if (!isfinite(ss)) goto done;
                if (map && f[j].square>0. && ss<1.e-6*f[j].square) {
                    /* Such a column has no implicit zeros on the fitting rows.
                       Shift the origin before evaluating tiny variances. */
                    double *v=coef+(size_t)j*c;
                    memset(v,0,c*sizeof(double));
                    double origin=0., sum=0., sq=0.;
                    for (int a=0; a<m; ++a) {
                        double value=sparse_at(x,rows[a],(int)ids[j]);
                        if (!a) origin=value;
                        double z=value-origin;
                        sum+=z; sq+=z*z;
                        if (classes) v[(int)target[a]]+=z;
                        else v[0]+=z*target[a];
                    }
                    mu=sum/m;
                    ss=sq-mu*sum;
                    f[j].offset=origin;
                }
                for (int a=0; a<c; ++a) {
                    double *v=coef+(size_t)j*c+a;
                    *v=ss>0. ? (*v-mu*sums[a])/ss : 0.;
                    if (!isfinite(*v)) goto done;
                }
                /* Accumulate exceptional columns once, with a stable shift
                   even for implicit zeros in the check sample. */
                if (map && f[j].offset) {
                    double *v=coef+(size_t)j*c;
                    for (int t=0; t<l; ++t) {
                        double z=sparse_at(x,rows[m+t],(int)ids[j])-f[j].offset;
                        double *out=buf+(3*(size_t)t+f[j].group)*c;
                        for (int a=0; a<c; ++a) out[a]+=z*v[a];
                    }
                    map[ids[j]]=0;
                }
            }
        }
        double y=target[i];
        if (!isfinite(y) || (classes && (y<0 || y>=classes || y!=(int)y))) goto done;
        int a=classes ? (int)y : 0;
        double weight=classes ? 1. : y;
        double *out=i<m ? NULL : buf+(size_t)3*(i-m)*c;
        if (i<m) sums[a]+=weight;
        else buf[3*len+(size_t)(i-m)*c+a]=weight;
        if (map) {
            for (int64_t t=start(x,rows[i]); t<start(x,rows[i]+1); ++t) {
                int j=map[column(x,t)]-1;
                if (j>=0) visit_group(f+j,coef+(size_t)j*c,c,entry(x,t),i<m,y,classes,out);
            }
        } else {
            for (int j=0; j<k; ++j)
                visit_group(f+j,coef+(size_t)j*c,c,dense_at(x,rows[i],(int)ids[j]),i<m,y,classes,out);
        }
    }
    /* Orthogonalize the three score matrices in retained-to-weak order
       after centering each response channel on the check rows. */
    double *Q=malloc(3*len*sizeof(double));
    if (!Q) { status=-1; goto done; }
    for (int i=0; i<l; ++i)
        for (int j=0; j<3; ++j)
            memcpy(Q+j*len+(size_t)i*c,buf+((size_t)3*i+j)*c,c*sizeof(double));
    double *Y=buf+3*len;
    for (int j=0; j<=3; ++j) {
        double *v=j<3 ? Q+j*len : Y;
        for (int a=0; a<c; ++a) {
            double sum=0.;
            for (int i=0; i<l; ++i) sum+=v[i*c+a];
            for (int i=0; i<l; ++i) v[i*c+a]-=sum/l;
        }
    }
    double total=frob(Y,Y,len);
    if (!(total>0.) || !isfinite(total)) { free(Q); status=1; goto done; }
    for (int j=0; j<3; ++j) {
        double *v=Q+j*len;
        double initial=frob(v,v,len);
        for (int a=0; a<j; ++a) {
            double *u=Q+a*len;
            double b=frob(u,v,len);
            for (size_t i=0; i<len; ++i) v[i]-=b*u[i];
        }
        double ss=frob(v,v,len);
        if (!isfinite(ss)) { free(Q); goto done; }
        double scale=ss>initial*1.e-12 ? 1./sqrt(ss) : 0.;
        for (size_t i=0; i<len; ++i) v[i]*=scale;
        double beta=frob(v,Y,len);
        gain[j]=beta*beta/total;
    }
    free(Q);
    status=0;
done:
    free(map); free(f); free(coef); free(buf);
    return status;
}
