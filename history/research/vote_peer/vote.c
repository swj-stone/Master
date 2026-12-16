/* V12 keeps the training sketch, width, pooled projection and symmetric
   sweep of the previous selectors. Only the exchange decision changes. */
#include "../substitute_peer/substitute.c"

enum { INSPECTED=REPLACED+1, BLOCKED };

/* For standardized u,v, test the normalized contrast (u-rv)/sqrt(1-r^2).
   The intercept is absent because all columns have been centered. */
static double contrast_score(const double *rhs, int p, int m, int c, int j, int peer,
                             double r, const double *coef) {
    double var=1.-r*r;
    if (var<=128.*DBL_EPSILON) return 0.;
    double gain=0.;
    for (int l=0; l<c; ++l) {
        const double *t=rhs+(size_t)l*p;
        double h=t[j]-r*(peer<0 ? m*coef[l] : t[peer]);
        gain+=h*h;
    }
    return gain/(var*(m+sqrt((double)m)));
}

/* Check only the chosen proposal, against all k *current* columns.
   Cauchy-Schwarz after projection on w rules out impossible matches. */
static int novel(const Matrix *x, const int64_t *rows, int m, int p,
                 const double *work, const double *origin, const double *rhs, int c,
                 const int64_t *cols, int k, const double *dot, int j,
                 const double *candidate, double fee) {
    double a=fabs(dot[j])/m;
    double span=sqrt(fmax(0.,(1.-a*a)*(1.-.95*.95)));
    double left=.95*a-span-1.e-10, right=.95*a+span+1.e-10;
    double peer[384];
    for (int t=0; t<k; ++t) {
        int h=(int)cols[t];
        double u=fabs(dot[h])/m;
        if (u<left || (a<.95 && u>right)) continue;
        sample_column(x,rows,m,p,h,work,origin,peer);
        double r=inner(candidate,peer,m)/m;
        if (fabs(r)>=.95 && contrast_score(rhs,p,m,c,j,h,r,NULL)<=fee) return 0;
    }
    return 1;
}

/* Find a signed proxy in the pooled direction or the remaining group.
   The nearest proxy is recomputed after each accepted removal. */
static double nearest_proxy(int d, int nd, const int *id, double corr[][NEAR],
                            const double *dot, int m, uint64_t active, int *peer) {
    *peer=-1;
    double r=dot[id[d]]/m;
    for (int j=0; j<nd; ++j) {
        if (j==d || !(active & (UINT64_C(1)<<j))) continue;
        if (fabs(corr[d][j])>fabs(r)+1.e-12) {
            r=corr[d][j];
            *peer=id[j];
        }
    }
    return r;
}

static int vote_exchange(const Matrix *x, const int64_t *rows, int m, int p,
                       const double *work, const double *origin, const double *rhs,
                       const double *target, int classes, const double *sums,
                       const int64_t *ids, int n, double rho, double penalty, double limit,
                       double energy, int64_t *cols, int k, int *stats, double *dot,
                       const double *scores, int policy) {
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
    if (!isfinite(fee)) return -2;
    projection(x,rows,m,p,work,origin,w,dot);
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
        if (!isfinite(g)) return -2;
        if (!inside) offer(outside,&na,WIDTH,g,j,0);
        else if (g>noise) offer(other,&np,CONTEXT,g,j,0);
    }
    stats[SCREENED]=na;
    stats[ATTEMPTED]=na>0;
    if (!nd || !na || outside[0].gain<=fee) return 0;
    stats[REPLACED]=1;
    int cap=nd<k/2 ? nd : k/2;
    if (cap>na) cap=na;
    if (cap>LIMIT) cap=LIMIT;
    stats[CAP]=cap;

    int size=nd+np+na, first=nd+np, status=0;
    int id[NLOCAL];
    uint64_t active=(UINT64_C(1)<<first)-1;
    double corr[NEAR][NEAR];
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
            if (i<nd) corr[i][t]=corr[t][i]=raw/m;
        }
    }
    for (int i=0; i<first; ++i) {
        status=toggle(q,b,size,c,i,1);
        if (status) goto done;
    }
    uint64_t rejected=0;
    while (stats[CHANGES]<cap) {
        int drop=-1, add=-1;
        double best=-1., lowest=0.;
        /* Order proposals by their current conditional gain. For a
           feasible incoming column choose which incumbent to retire
           separately, preserving the local objective decrease. */
        for (int d=0; d<nd; ++d) {
            if (!(active & (UINT64_C(1)<<d))) continue;
            double price=-1./q[d][d];
            double cost=price*inner(b+d*c,b+d*c,c);
            if (!(price>0.) || !isfinite(cost)) {status=-2; goto done;}
            if (price-lambda>limit*m || cost>noise) continue;
            double key=scores[id[d]];
            if (policy==5) key=cost;
            else if (policy) {
                int h;
                double r=nearest_proxy(d,nd,id,corr,dot,m,active,&h);
                double gap=fmax(0.,1.-r*r);
                if ((policy==2 || policy==3) &&
                     contrast_score(rhs,p,m,c,id[d],h,r,coef)>(1.+log1p(nd))*noise) continue;
                if ((policy==1 || policy==3) && gap>.25/lambda) key+=energy;
                if (policy==4) key=gap;
                if (policy==6) key*=gap;
                if (policy==7) key*=sqrt(gap);
            }
            for (int a=first; a<size; ++a) {
                if ((active | rejected) & (UINT64_C(1)<<a)) continue;
                double strength=inner(b+a*c,b+a*c,c)/q[a][a];
                if (strength<best-tie) continue;
                double h=price*q[a][d];
                double denom=q[a][a]+h*q[a][d], norm=0.;
                for (int l=0; l<c; ++l) {
                    double z=b[a*c+l]+h*b[d*c+l];
                    norm+=z*z;
                }
                double gain=norm/denom-cost;
                if (!(denom>0.) || !isfinite(gain)) {status=-2; goto done;}
                if (gain<=fee) continue;
                if (add<0 || strength>best+tie || (fabs(strength-best)<=tie &&
                    (id[a]<id[add] || (a==add && (key<lowest-tie ||
                    (fabs(key-lowest)<=tie && id[d]>id[drop])))))) {
                    best=strength; lowest=key; add=a; drop=d;
                }
            }
        }
        if (add<0) break;
        ++stats[INSPECTED];
        if (!novel(x,rows,m,p,work,origin,rhs,c,cols,k,dot,id[add],data+add*m,fee)) {
            ++stats[BLOCKED];
            rejected|=UINT64_C(1)<<add;
            continue;
        }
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

EXPORT int vote(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *sums,
                    const int64_t *peers, double energy, double rho, double penalty, double limit,
                    int policy,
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
            int rc=vote_exchange(x,rows,m,p,work,origin,rhs,target,classes,sums,
                                 ids,n,rho,penalty,limit,energy,cols,k,stats,scratch,scores,policy);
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
