/* Keep V4's statistics alive until the residual vote has finished.
   The same scan handles shifted dense columns and canonical sparse rows. */
#include "../fused_peer/fused.c"

enum { ACTIVATED, BUDGET, EXCHANGED };

static double product(const double *work, const int64_t *peers, int p, int m,
                      int c, int a, int j) {
    int h=(int)peers[a];
    const double *scale=work+p, *cross=work+(2+c+a)*(size_t)p;
    return (cross[j]-work[j]*(work[h]/m))*scale[j]*scale[h];
}

/* Solve (Z_B' Z_B + sqrt(m) I) beta = Z_B' Y via Cholesky.
   Components of beta are stored contiguously for each anchor. */
static double project(const double *work, const int64_t *peers, int p, int m, int c,
                      int n, const int *slot, double energy, double *beta) {
    double L[H][H]={{0.}};
    const double penalty=sqrt((double)m);
    const double *rhs=work+2*(size_t)p;
    for (int a=0; a<n; ++a) {
        int j=(int)peers[slot[a]];
        for (int b=0; b<=a; ++b) {
            double v=a==b ? m+penalty : product(work,peers,p,m,c,slot[b],j);
            for (int d=0; d<b; ++d) v-=L[a][d]*L[b][d];
            if (a==b && !(v>0.)) return -1.;
            L[a][b]=a==b ? sqrt(v) : v/L[b][b];
        }
        for (int t=0; t<c; ++t) {
            double v=rhs[t*(size_t)p+j];
            for (int b=0; b<a; ++b) v-=L[a][b]*beta[b*c+t];
            beta[a*c+t]=v/L[a][a];
        }
    }
    for (int a=n-1; a>=0; --a) {
        int j=(int)peers[slot[a]];
        for (int t=0; t<c; ++t) {
            double v=beta[a*c+t];
            for (int b=a+1; b<n; ++b) v-=L[b][a]*beta[b*c+t];
            v/=L[a][a];
            beta[a*c+t]=v;
            energy-=v*(rhs[t*(size_t)p+j]+penalty*v);
        }
    }
    return isfinite(energy) ? fmax(0.,energy) : -1.;
}

/* If the panel does not cover a common direction in S, leave S untouched.
   A protected core, including the entire regression basis, survives every vote. */
static int refine(const double *work, const int64_t *peers, int p, int m, int c,
                  int k, double energy, int adjusted, double *scores, double *scratch,
                  int64_t *cols, int *stats) {
    int slot[H], n=0;
    double coverage=0.;
    for (int a=0; a<H; ++a) {
        int h=(int)peers[a], lo=0, hi=k;
        while (lo<hi) {
            int mid=lo+(hi-lo)/2;
            if (cols[mid]<h) lo=mid+1;
            else hi=mid;
        }
        if (lo==k || cols[lo]!=h || !work[p+h]) continue;
        slot[n++]=a;
        double sum=0.;
        for (int i=0; i<k; ++i) {
            int j=(int)cols[i];
            if (j==h) continue;
            double corr=product(work,peers,p,m,c,a,j)/m;
            sum+=corr*corr;
        }
        coverage=fmax(coverage,sum);
    }
    if (!n || coverage<=fmax(1.,.25*(k-1))) return 0;
    int budget=k/2;
    if (budget>p-k) budget=p-k;
    if (budget>k-n) budget=k-n;
    if (!budget) return 0;
    double beta[H*384];
    double remaining=project(work,peers,p,m,c,n,slot,energy,beta);
    if (remaining<0.) return -2;
    int64_t *picked=malloc((size_t)p*sizeof(int64_t));
    unsigned char *state=calloc((size_t)p,1);
    if (!picked || !state) { free(picked); free(state); return -1; }
    int result=0;
    for (int i=0; i<k; ++i) state[cols[i]]=1;
    /* Restrict the core partition to known incumbents, even at a tied cutoff. */
    for (int j=0; j<p; ++j) if (!state[j]) scores[j]=-1.;
    for (int a=0; a<n; ++a) scores[peers[slot[a]]]=DBL_MAX;
    if (!support(scores,scratch,p,k-budget,picked)) goto done;
    for (int i=0; i<k-budget; ++i) state[picked[i]]=2;
    /* The maximum of many null scores can be much larger than their mean.
       The log factor is a search penalty, not a calibrated significance test. */
    const double multiplicity=adjusted ? 2.*log1p((double)(p-k)) : 1.;
    const double diag=m+sqrt((double)m), inertia=multiplicity*m*remaining/((m-1)*diag);
    const double *rhs=work+2*(size_t)p;
    for (int j=0; j<p; ++j) {
        if (state[j]==2) { scores[j]=DBL_MAX; continue; }
        double v[384], norm=0.;
        for (int t=0; t<c; ++t) v[t]=rhs[t*(size_t)p+j];
        for (int a=0; a<n; ++a) {
            double dot=product(work,peers,p,m,c,slot[a],j);
            for (int t=0; t<c; ++t) v[t]-=dot*beta[a*c+t];
        }
        for (int t=0; t<c; ++t) norm+=v[t]*v[t];
        if (!isfinite(norm)) { result=-2; goto done; }
        scores[j]=norm/diag+(state[j] ? inertia : 0.);
    }
    if (!support(scores,scratch,p,k,picked)) goto done;
    stats[ACTIVATED]=1;
    stats[BUDGET]=budget;
    for (int i=0; i<k; ++i) {
        stats[EXCHANGED]+=!state[picked[i]];
        cols[i]=picked[i];
    }
done:
    free(picked);
    free(state);
    return result;
}

EXPORT int residual(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *sums,
                    const int64_t *peers, double energy, int adjusted,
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
        int error=refine(work,peers,p,m,c,k,energy,adjusted,scores,scratch,cols,stats);
        if (error) { status=error; goto done; }
    }
    status=k;
done:
    free(work);
    return status;
}
