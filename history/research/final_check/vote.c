/* Use the same sufficient statistics as the residual vote. */
#include "../residual_peer/residual.c"

/* Final rule uses ceil(1.5*r) independent draws. Positive values of the last
   argument reproduce exploratory, continuously interpolated draw counts. */
static int occupied(double *s, int p, double b, double noise, double pilot) {
    int r=0;
    long double sum=0., distinct=0.;
    for (int j=0; j<p; ++j) {
        if (s[j]<=noise) s[j]=0.;
        if (s[j]>0.) {
            ++r;
            sum+=weight(s[j],b);
        }
    }
    if (!r) return p;
    if (r==1) return 1;
    const double trials=pilot>0. ? pilot*r : ceil(1.5*r);
    for (int j=0; j<p; ++j) if (s[j]>0.) {
        double prob=(double)(weight(s[j],b)/sum);
        distinct+=prob>=1. ? 1. : -expm1(trials*log1p(-prob));
    }
    long double near=roundl(distinct);
    if (fabsl(distinct-near)<=64.*DBL_EPSILON*distinct) distinct=near;
    int k=(int)ceill(distinct);
    return k<1 ? 1 : k>r ? r : k;
}

EXPORT int vote(const Matrix *x, const int64_t *rows, int m, int p,
                const double *target, int classes, const double *sums,
                const int64_t *peers, double energy, double shrink, double draws,
                double *scores, int64_t *cols, int *stats) {
    if (m<1 || m>384 || classes<0 || classes>m || p<=32) return -2;
    int c=classes ? classes : 1, status=-1;
    double *work=calloc((size_t)p*(3+c+H),sizeof(double));
    if (!work) return -1;
    if (scan(x,rows,m,p,target,classes,peers,work,cols)) goto done;
    double *scale=work+p, *rhs=scale+p, *scratch=rhs+(c+H)*(size_t)p;
    const double diag=m+sqrt((double)m), b=m>1 ? m*energy/((m-1)*diag) : 0.;
    const double eps=32.*m*DBL_EPSILON, floor=eps*eps*fmax(1.,energy);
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
        scores[j]=norm/diag>floor && energy>0. ? norm/diag : 0.;
    }
    for (int j=0; j<p; ++j) if (scores[j]>0.) {
        double d=peer_mean(work,peers,j,scores[j],p,m,c);
        if (!isfinite(d)) goto done;
        scores[j]=fmin(scores[j],d);
    }
    int k,positive;
    if (draws==0.) {
        /* When the centered design cannot have full column rank,
           do not expand beyond the collision-based effective size. */
        k=choose_width(scores,p,floor,b,0,&positive);
        if (k<1) goto done;
        int cap=p>=m ? k : p;
        if (positive>1) {
            int len=occupied(scores,p,b,floor,0.);
            k=len<cap ? len : cap;
        }
    } else {
        k=occupied(scores,p,shrink*b,floor,draws);
    }
    /* Sum order can otherwise decide which of hundreds of equally
       informative indicators survive. Width uses the unrounded votes. */
    if (draws==0.) {
        for (int j=0; j<p; ++j) if (scores[j]>0.) {
            int exponent;
            double fraction=frexp(scores[j],&exponent);
            scores[j]=ldexp(nearbyint(fraction*0x1p30),exponent-30);
        }
    }
    stats[3]=support(scores,scratch,p,k,cols);
    if (stats[3] && k>=3 && k<p && energy>0.) {
        int error=refine(work,peers,p,m,c,k,energy,0,scores,scratch,cols,stats);
        if (error) { status=error; goto done; }
    }
    status=k;
done:
    free(work);
    return status;
}
