/* V13: V12 proposals and a separate wide fallback. The only extra
   full-width projection is on wide tables without a V12 exchange. */
#include "../vote_peer/vote.c"

enum { PROPOSED, ACCEPTED, WIDE_SCAN, GENERATED, VALIDATION, FRESH, V12_SWAPS };

static int order_id(const void *a, const void *b) {
    return (int)(*(const int64_t*)a-*(const int64_t*)b);
}

/* A common set of at most H high-vote incumbents. Only shared columns
   are eligible for the PRESS model. */
static int common(const int64_t *base, const int64_t *other, int k,
                  const double *scores, int64_t *ids) {
    Option best[H];
    int size=0, t=0;
    for (int i=0; i<k; ++i) {
        int j=(int)base[i];
        if (other) {
            while (t<k && other[t]<j) ++t;
            if (t==k || other[t]!=j) continue;
        }
        if (scores[j]>0.) offer(best,&size,H,scores[j],j,0);
    }
    for (int t=0; t<size; ++t) ids[t]=best[t].j;
    return size;
}

/* Accumulate the group with signs aligned to the top feature's response
   direction. Marginally silent outsiders are included in this scan. */
static int expand(const Matrix *x, const int64_t *rows, int m, int p,
                  const double *work, const double *origin, const double *rhs, int c,
                  double energy, double *dot, const double *scores,
                  const int64_t *base, int k, int64_t *context, int nc,
                  int cap, int64_t *drops, int64_t *adds) {
    double w[384]={0.}, z[384], coef[384]={0.}, signs[H];
    if (!nc) return 0;
    for (int t=0; t<nc; ++t) {
        int j=(int)context[t];
        double alignment=0.;
        for (int l=0; l<c; ++l)
            alignment+=rhs[(size_t)l*p+j]*rhs[(size_t)l*p+context[0]];
        sample_column(x,rows,m,p,j,work,origin,z);
        double sign=signs[t]=alignment<0. ? -1. : 1.;
        for (int i=0; i<m; ++i) w[i]+=sign*z[i];
    }
    double ss=inner(w,w,m);
    if (ss<=DBL_EPSILON*m) return 0;
    double factor=sqrt(m/ss);
    for (int i=0; i<m; ++i) w[i]*=factor;
    projection(x,rows,m,p,work,origin,w,dot);
    for (int l=0; l<c; ++l)
        for (int t=0; t<nc; ++t) {
            int j=(int)context[t];
            coef[l]+=signs[t]*factor*rhs[(size_t)l*p+j]/m;
        }
    double remaining=fmax(0.,energy-m*inner(coef,coef,c));
    double lambda=sqrt((double)m), fee=m*remaining/((m-1)*(m+lambda));
    Option low[WIDTH], high[WIDTH];
    int nd=0, na=0, pos=0;
    for (int j=0; j<p; ++j) {
        int inside=pos<k && base[pos]==j;
        if (inside) ++pos;
        if (!inside && !work[p+j]) continue;
        double gap=fmax(0.,1.-(dot[j]/m)*(dot[j]/m));
        double g=conditioned(rhs,c,p,j,coef,dot[j],lambda+m*gap,
                             64.*DBL_EPSILON*fmax(1.,energy),NULL);
        if (!isfinite(g)) return -2;
        if (inside) {
            int fixed=0;
            for (int t=0; t<nc; ++t) fixed|=(context[t]==j);
            if (!fixed) offer(low,&nd,cap,g+scores[j]*gap,j,1);
        } else if (g>fee) offer(high,&na,cap,g,j,0);
    }
    int n=0;
    while (n<na && n<nd && high[n].gain>fee-low[n].gain) {
        drops[n]=-low[n].j;
        adds[n]=high[n].j;
        ++n;
    }
    return n;
}

/* Pair the cheapest removed votes with the highest incoming votes.
   Retain V12's final proposal set; do not require replaying its swaps. */
static int pair_up(const int64_t *base,const int64_t *final,int k,const double *scores,
                   int n,int64_t *drops,int64_t *adds) {
    Option *buf=malloc((size_t)(2*n)*sizeof(Option));
    if (!buf) return -1;
    int nd=0, na=0, i=0, j=0;
    while (i<k || j<k) {
        if (i<k && (j==k || base[i]<final[j])) {
            int d=(int)base[i++];
            if (nd>=n) {free(buf); return -2;}
            buf[nd++]=(Option){-scores[d],-d};
        } else if (j<k && (i==k || final[j]<base[i])) {
            int a=(int)final[j++];
            if (na>=n) {free(buf); return -2;}
            buf[n+na++]=(Option){scores[a],a};
        } else {++i; ++j;}
    }
    if (nd!=n || na!=n) {free(buf); return -2;}
    qsort(buf,n,sizeof(Option),descending);
    qsort(buf+n,n,sizeof(Option),descending);
    for (int t=0; t<n; ++t) {
        drops[t]=-buf[t].j;
        adds[t]=buf[n+t].j;
    }
    free(buf);
    return 0;
}
EXPORT int discover(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *sums,
                    const int64_t *peers, double energy, int threshold, int cap,
                    double *scores, int64_t *cols, int *stats, int64_t *context) {
    const double rho=.80, penalty=1., limit=.10;
    int policy=4, state[12]={0};
    int64_t ids[H];
    int64_t *base=cols+p, *drops=cols+2*(size_t)p, *adds=cols+3*(size_t)p;
    if (m<1 || m>384 || classes<0 || classes>m || p<=32) return -2;
    int c=classes ? classes : 1, status=-1;
    double *work=calloc((size_t)p*(5+c+H),sizeof(double));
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
    state[NATIVE]=support(scores,scratch,p,k,cols);
    if (state[NATIVE] && k>=3 && k<p && m>1 && energy>0.) {
        memcpy(base,cols,(size_t)k*sizeof(*base));
        double w[384]={0.};
        state[PROBED]=1;
        int n=leaders(x,rows,m,p,work,origin,scores,cols,k,rho,ids,w);
        if (n<0) goto done;
        if (n) {
            state[ADAPTIVE]=1;
            state[ANCHOR_COUNT]=n;
            int rc=vote_exchange(x,rows,m,p,work,origin,rhs,target,classes,sums,
                                 ids,n,rho,penalty,limit,energy,cols,k,state,scratch,scores,policy);
            if (rc) {status=rc; goto done;}
        } else {
            int prior[3]={0};
            double *aux=scratch+p;
            memcpy(aux,scores,(size_t)p*sizeof(double));
            int rc=refine(work,peers,p,m,c,k,energy,0,aux,scratch,cols,prior);
            if (rc) {status=rc; goto done;}
            if (prior[ACTIVATED]) {
                state[CAP]=prior[BUDGET];
                state[CHANGES]=prior[EXCHANGED];
            }
        }
        int count=state[CHANGES];
        stats[V12_SWAPS]=count;
        if (count>0) {
            context[H]=common(base,cols,k,scores,context);
            int rc=pair_up(base,cols,k,scores,count,drops,adds);
            if (rc) {status=rc; goto done;}
        } else if (threshold>0 && p>=threshold && k>H) {
            stats[WIDE_SCAN]=1;
            context[H]=common(base,NULL,k,scores,context);
            int max_pairs=cap<k/2 ? cap : k/2;
            count=expand(x,rows,m,p,work,origin,rhs,c,energy,scratch,scores,base,k,
                         context,(int)context[H],max_pairs,drops,adds);
            if (count<0) {status=count; goto done;}
            stats[GENERATED]=count;
        }
        stats[PROPOSED]=count;
        if (count) memcpy(cols,base,(size_t)k*sizeof(*cols));
    }
    /* Keep the original width if the bounded selection partition needs
       the same Python sorting fallback as V12. */
    status=state[NATIVE] ? k : -3-k;
done:
    free(work);
    return status;
}


/* If the current ridge smoother is 11'/n + QQ', the next centered
   column z adds vv' where v = (I-QQ')z / sqrt(lambda+z'(I-QQ')z).
   This uses a fixed scale and lambda even when scoring a deleted row. */
static int direction(const Matrix *x,const int64_t *rows,int n,int j,
                     const double *q,int nc,double *v) {
    double z[384], mean=0., origin=read_at(x,rows[0],j);
    for (int i=0; i<n; ++i) {
        z[i]=read_at(x,rows[i],j)-origin;
        mean+=z[i];
    }
    for (int i=0; i<n; ++i) z[i]-=mean/n;
    double ss=inner(z,z,n);
    if (!isfinite(ss)) return -2;
    double scale=ss>0. ? sqrt(n/ss) : 0.;
    for (int i=0; i<n; ++i) v[i]=z[i]*=scale;
    for (int h=0; h<nc; ++h) {
        const double *u=q+h*n;
        double a=inner(z,u,n);
        for (int i=0; i<n; ++i) v[i]-=a*u[i];
    }
    double d=sqrt((double)n)+inner(z,v,n);
    if (!(d>0.) || !isfinite(d)) return -2;
    double norm=1./sqrt(d);
    for (int i=0; i<n; ++i) v[i]*=norm;
    return 0;
}

static int deleted_error(const double *y,const double *res,const double *diag,
                         const double *v,int n,int c,double *loss) {
    memset(loss,0,(size_t)n*sizeof(double));
    for (int a=0; a<c; ++a) {
        double t=v ? inner(v,y+a*n,n) : 0.;
        for (int i=0; i<n; ++i) {
            double e=res[a*n+i]-(v ? v[i]*t : 0.);
            loss[i]+=e*e;
        }
    }
    for (int i=0; i<n; ++i) {
        double den=1.-diag[i]-(v ? v[i]*v[i] : 0.);
        if (!(den>0.)) return -2;
        loss[i]/=den*den;
        if (!isfinite(loss[i])) return -2;
    }
    return 0;
}

/* For the pair of per-row PRESS differences return sums and estimated
   standard errors of the sums. Rows are dependent: a margin, not a test. */
static void delta(const double *a,const double *b,int n,double *out) {
    double total=0., sq=0.;
    for (int i=0; i<n; ++i) {
        double d=a[i]-b[i];
        total+=d;
        sq+=d*d;
    }
    out[0]=total;
    out[1]=sqrt(fmax(0.,(n*sq-total*total)/(n-1)));
}

EXPORT int press(const Matrix *x,const int64_t *rows,int n,int p,
                 const double *target,int classes,const double *sums,
                 int64_t *cols,int k,const int64_t *context,int count,double margin,
                 double *trace) {
    int c=classes ? classes : 1, nc=(int)context[H];
    if (n<2 || n>384 || c<1 || c>n || nc<0 || nc>H || count<1 || count>k) return -2;
    int64_t *drops=cols+2*(size_t)p, *adds=cols+3*(size_t)p;
    double q[H*384], v[384], diag[384], base[384], loss[2][384];
    double *y=malloc(2*(size_t)n*c*sizeof(double));
    if (!y) return -1;
    double *res=y+n*c;
    int status=-2, total=0;
    for (int a=0; a<c; ++a)
        for (int i=0; i<n; ++i)
            res[a*n+i]=y[a*n+i]=(classes ? target[i]==a : target[i])-sums[a]/n;
    for (int i=0; i<n; ++i) diag[i]=1./n;
    for (int h=0; h<nc; ++h) {
        double *u=q+h*n;
        if (direction(x,rows,n,(int)context[h],q,h,u)) goto done;
        for (int i=0; i<n; ++i) diag[i]+=u[i]*u[i];
        for (int a=0; a<c; ++a) {
            double beta=inner(u,y+a*n,n);
            for (int i=0; i<n; ++i) res[a*n+i]-=beta*u[i];
        }
    }
    if (deleted_error(y,res,diag,NULL,n,c,base)) goto done;
    for (int t=0; t<count; ++t) {
        for (int a=0; a<2; ++a) {
            int j=(int)(a ? adds[t] : drops[t]);
            if (direction(x,rows,n,j,q,nc,v) || deleted_error(y,res,diag,v,n,c,loss[a])) goto done;
        }
        double d[4];
        delta(loss[0],loss[1],n,d);
        delta(base,loss[1],n,d+2);
        if (trace) memcpy(trace+4*t,d,sizeof(d));
        double tol=1.e-10*n;
        if (d[0]<=tol+margin*d[1] || d[2]<=tol+margin*d[3]) continue;
        int lo=0, hi=k;
        while (lo<hi) {
            int mid=lo+(hi-lo)/2;
            if (cols[p+mid]<drops[t]) lo=mid+1; else hi=mid;
        }
        if (lo>=k || cols[p+lo]!=drops[t]) goto done;
        cols[lo]=adds[t];
        ++total;
    }
    if (total) qsort(cols,k,sizeof(int64_t),order_id);
    status=total;
done:
    free(y);
    return status;
}
