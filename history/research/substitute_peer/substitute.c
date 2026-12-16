/* V11 reuses V10 and its saved Z'w vector. A failed deletion screen is
   reconsidered in a local ridge model, with no new full matrix pass. */
#include "../guarded_peer/guarded.c"

enum { ATTEMPTED=SCREENED+1, REPLACED, NEAR=12, CONTEXT=4, NLOCAL=NEAR+CONTEXT+WIDTH };

/* Symmetric sweep. The fitted block is -H_B^{-1}, its response rows are
   the fitted coefficients. The active-to-inactive block holds regression
   coefficients. Remaining variables carry their Schur complement and RHS.
   Reverse sweep has the opposite sign on the off-diagonal pivot entries. */
static int toggle(double q[][NLOCAL], double *b, int n, int c, int j, int add) {
    double pivot=q[j][j];
    if (!(add ? pivot>0. : pivot<0.) || !isfinite(pivot)) return -2;
    double inv=1./pivot, factor=add ? inv : -inv;
    for (int i=0; i<n; ++i) {
        if (i==j) continue;
        double r=q[i][j]*inv;
        for (int a=0; a<n; ++a) if (a!=j) q[i][a]-=r*q[j][a];
        for (int a=0; a<c; ++a) b[i*c+a]-=r*b[j*c+a];
    }
    for (int i=0; i<n; ++i)
        if (i!=j) q[j][i]=q[i][j]=factor*q[j][i];
    for (int a=0; a<c; ++a) b[j*c+a]*=factor;
    q[j][j]=-inv;
    return 0;
}

static int retry_local(const Matrix *x, const int64_t *rows, int m, int p,
                       const double *work, const double *origin, const double *rhs,
                       const double *target, int classes, const double *sums,
                       const int64_t *ids, int n, double rho, double penalty, double limit,
                       double energy, int64_t *cols, int k, int *stats, const double *dot) {
    int fixed=(n+1)/2, c=classes ? classes : 1;
    double w[384], coef[384]={0.}, sw=0., loss=0.;
    pool_direction(x,rows,m,p,work,origin,ids,fixed,w);
    for (int i=0; i<m; ++i) {
        sw+=w[i];
        if (classes) coef[(int)target[i]]+=w[i];
        else coef[0]+=w[i]*target[i];
    }
    for (int l=0; l<c; ++l) {
        double mean=sums[l]/m;
        coef[l]=(coef[l]-mean*sw)/m;
        for (int i=0; i<m; ++i) {
            double y=classes ? (target[i]==l) : target[i];
            double r=y-mean-w[i]*coef[l];
            loss+=r*r;
        }
    }
    const double lambda=sqrt((double)m), D=m+lambda;
    const double floor=64.*DBL_EPSILON*fmax(1.,energy);
    const double noise=m*loss/((m-1)*D);
    const double fee=(1.+penalty*log1p((double)(p-k)))*noise;
    const double tie=1.e-10*fmax(1.,energy);
    Option nearest[NEAR], other[CONTEXT], outside[WIDTH];
    int nd=0, np=0, na=0, pos=0;
    for (int j=0; j<p; ++j) {
        int inside=pos<k && cols[pos]==j;
        if (inside) {
            ++pos;
            int keep=0;
            for (int t=0; t<fixed; ++t) keep|=ids[t]==j;
            if (keep) continue;
        }
        if (fabs(dot[j])>=rho*m) {
            if (inside) offer(nearest,&nd,NEAR,fabs(dot[j]),j,0);
            continue;
        }
        double d=fmax(lambda,D-dot[j]*dot[j]/m);
        double g=conditioned(rhs,c,p,j,coef,dot[j],d,floor,NULL);
        if (!inside) offer(outside,&na,WIDTH,g,j,0);
        else if (g>noise) offer(other,&np,CONTEXT,g,j,0);
    }
    if (!nd || !na || outside[0].gain<=fee) return 0;
    stats[REPLACED]=1;
    int cap=nd<k/2 ? nd : k/2;
    if (cap>na) cap=na;
    if (cap>LIMIT) cap=LIMIT;
    stats[CAP]=cap;

    int size=nd+np+na, first=nd+np, status=0;
    int id[NLOCAL];
    uint64_t active=(UINT64_C(1)<<first)-1, duplicate[NLOCAL]={0};
    double q[NLOCAL][NLOCAL];
    double *data=malloc((size_t)size*(m+c)*sizeof(double));
    if (!data) return -1;
    double *b=data+size*m;
    for (int i=0; i<size; ++i) {
        int j=i<nd ? nearest[i].j : i<first ? other[i-nd].j : outside[i-first].j;
        id[i]=j;
        sample_column(x,rows,m,p,j,work,origin,data+i*m);
        for (int l=0; l<c; ++l) b[i*c+l]=rhs[l*(size_t)p+j]-dot[j]*coef[l];
        for (int t=0; t<=i; ++t) {
            double raw=inner(data+i*m,data+t*m,m);
            q[i][t]=q[t][i]=raw-dot[j]*dot[id[t]]/m+(i==t ? lambda : 0.);
            if (i!=t && fabs(raw)>=.95*m) {
                duplicate[i]|=UINT64_C(1)<<t;
                duplicate[t]|=UINT64_C(1)<<i;
            }
        }
    }
    for (int i=0; i<first; ++i) {
        status=toggle(q,b,size,c,i,1);
        if (status) goto done;
    }
    while (stats[CHANGES]<cap) {
        int drop=-1, add=-1;
        double best=0.;
        for (int d=0; d<nd; ++d) {
            if (!(active & (UINT64_C(1)<<d))) continue;
            /* Reciprocal inverse diagonal = ridge penalty plus the optimal
               regularized reconstruction loss against B without d. */
            double price=-1./q[d][d];
            double cost=price*inner(b+d*c,b+d*c,c);
            if (!(price>0.) || !isfinite(cost)) {status=-2; goto done;}
            if (price-lambda>limit*m || cost>noise) continue;
            for (int a=first; a<size; ++a) {
                if ((active & (UINT64_C(1)<<a)) || (active & duplicate[a])) continue;
                /* Hypothetically remove d, then add a to that smaller basis. */
                double h=price*q[a][d];
                double denom=q[a][a]+h*q[a][d], norm=0.;
                for (int l=0; l<c; ++l) {
                    double z=b[a*c+l]+h*b[d*c+l];
                    norm+=z*z;
                }
                double gain=norm/denom-cost;
                if (!(denom>0.) || !isfinite(gain)) {status=-2; goto done;}
                if (gain<=fee) continue;
                if (add<0 || gain>best+tie ||
                    (fabs(gain-best)<=tie && (id[a]<id[add] ||
                       (id[a]==id[add] && id[d]>id[drop])))) {
                    best=gain; add=a; drop=d;
                }
            }
        }
        if (add<0) break;
        int t=0;
        while (t<k && cols[t]!=id[drop]) ++t;
        if (t==k) {status=-2; goto done;}
        cols[t]=id[add];
        while (t>0 && cols[t]<cols[t-1]) { cols[t]=cols[t-1]; cols[--t]=id[add]; }
        while (t+1<k && cols[t]>cols[t+1]) { cols[t]=cols[t+1]; cols[++t]=id[add]; }
        active^=(UINT64_C(1)<<drop)|(UINT64_C(1)<<add);
        ++stats[STEPS];
        if (++stats[CHANGES]==cap) break;
        if (toggle(q,b,size,c,drop,0) || toggle(q,b,size,c,add,1)) {status=-2; goto done;}
    }
done:
    free(data);
    return status;
}

/* Keep the training scan local so the retry can consume V10's moments
   before the workspace and the pooled projection are released. */
EXPORT int substitute(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *sums,
                    const int64_t *peers, double energy, double rho, double penalty, double limit,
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
            int rc=guarded_sequence(x,rows,m,p,work,origin,rhs,target,classes,sums,
                               ids,n,rho,penalty,energy,cols,k,stats,scratch);
            if (!rc && !stats[CAP] && stats[SCREENED]) {
                stats[ATTEMPTED]=1;
                rc=retry_local(x,rows,m,p,work,origin,rhs,target,classes,sums,
                               ids,n,rho,penalty,limit,energy,cols,k,stats,scratch);
            }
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
