/* Share the shifted moments, sparse repairs, conditional gains and stable
   full-width calculation with V2. No additional BLAS or compiler flags. */
#include "../selective_peer/kernels.c"

enum { EVALUATED, POSITIVE, LO, HI, RESOLVED, SKIPPED, ZERO };

static inline double weight(double gain, double b) {
    return gain * (gain / (gain + b));
}

/* A log histogram proposes a small tail. The budget is a scheduling heuristic:
   2*S/Q approximates the sensitivity of S^2/Q to a unit of tiny weights.
   Correctness depends only on certify(), never on this proposal. */
static double tail_cutoff(const double *gain, int p, double b) {
    enum { BINS=80, TOP=10 };  /* gain <= response energy <= 384 */
    double mass[BINS] = {0.}, s=0., q=0.;
    for (int j=0; j<p; ++j) {
        if (gain[j] == 0.) continue;
        double w = weight(gain[j], b);
        int exponent;
        frexp(w, &exponent);
        int t = TOP-exponent;
        if (t < 0) return 0.;
        mass[t<BINS ? t : BINS-1] += w;
        s += w;
        q += w*w;
    }
    if (!(s>0.)) return 0.;
    double budget = 0.10*q/s;
    for (int t=BINS-1; t>=0; --t) {
        if (mass[t] > budget) return ldexp(1., TOP-t-1);
        budget -= mass[t];
    }
    return 0.;
}

/* Exact head: S=sum w, Q=sum w^2. Unseen tail: 0 <= w_j <= w(g_j).
   R is in [S^2/(Q+V), (S+U)^2/Q] for upper sums U,V over this tail.
   If Q >= max_tail_weight*(S+U), every partial derivative on the box
   is nonnegative. In that case the two endpoint ratios are tighter. */
static int certify(const double *score, const int64_t *head, int n, double b,
                   double floor, long double u, long double v, double largest,
                   int p, int *info) {
    long double s=0., q=0.;
    int ahead=0;
    for (int i=0; i<n; ++i) {
        double a=score[head[i]];
        if (a<=floor) continue;
        long double w=weight(a,b);
        s+=w;
        q+=w*w;
        ahead+=a>largest;
    }
    info[LO]=1;
    info[HI]=p;
    if (!(q>0.)) return 0;
    long double sum=s+u, lo=s*s/(q+v), hi=sum*sum/q;
    /* Pad outward for floating accumulation and the integer snap in
       choose_width. Use the wider bounds near the derivative boundary. */
    long double eps=(256.L+16.L*p)*DBL_EPSILON;
    if (q > weight(largest,b)*sum*(1+eps)) {
        lo=s*s/q;
        hi=sum*sum/(q+v);
    }
    lo=ceill(lo-eps*(1+lo));
    hi=ceill(hi+eps*(1+hi));
    int kmin=lo>1 ? (int)lo : 1;
    int kmax=hi<p ? (int)hi : p;
    if (kmin>kmax) return 0;
    info[LO]=kmin;
    info[HI]=kmax;
    return kmin==kmax && ahead>=kmax ? kmax : 0;
}

/* If all panel columns are constant, each vote is the marginal gain.
   Reproduce the summation in conditional() even for last-bit ties. */
static void constant_panel(double *score, int p, const int64_t *peers, int h) {
    for (int j=0; j<p; ++j) {
        int count=h;
        for (int a=0; a<h; ++a) count-=peers[a]==j;
        double total=0.;
        for (int a=0; a<count; ++a) total+=score[j];
        score[j]=fmin(score[j], total/count);
    }
}

EXPORT int adaptive(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *ysum,
                    const int64_t *peers, int h, double energy, int prune,
                    double *score, int *info) {
    int c=classes ? classes : 1;
    double *work=calloc((size_t)(3+c)*p, sizeof(double));
    int64_t *ids=malloc((size_t)p*sizeof(int64_t));
    int result=-1, used=0, ignored;
    if (!work || !ids) goto end;
    result=-2;
    if (moments(x,rows,m,p,target,classes,ysum,work,score)) goto end;
    double noise=32.*m*DBL_EPSILON;
    double floor=noise*noise*fmax(1.,energy);
    double b=m>1 ? m*energy/((m-1)*(m+sqrt((double)m))) : 0.;
    for (int j=0; j<p; ++j) {
        if (!isfinite(score[j])) goto end;
        if (energy==0. || score[j]<=floor) score[j]=0.;
        info[POSITIVE]+=score[j]>0.;
    }
    info[ZERO]=p-info[POSITIVE];
    int active=0;
    for (int t=0; t<h; ++t) active+=work[p+peers[t]]!=0.;
    if (!prune) {
        for (int j=0; j<p; ++j) ids[j]=j;
        used=p;
        result=conditional(x,rows,m,p,c,work,peers,h,ids,p,score);
        if (result) goto end;
    } else if (active==0) {
        constant_panel(score,p,peers,h);
    } else if (info[POSITIVE]) {
        double cutoff=tail_cutoff(score,p,b), largest=0.;
        long double u=0., v=0.;
        int start=p;
        for (int j=0; j<p; ++j) {
            if (score[j]==0.) continue;
            double w=weight(score[j],b);
            if (w>=cutoff) {
                ids[used++]=j;
            } else {
                ids[--start]=j;
                largest=fmax(largest,score[j]);
                u+=w;
                v+=(long double)w*w;
            }
        }
        if (used) {
            result=conditional(x,rows,m,p,c,work,peers,h,ids,used,score);
            if (result) goto end;
        }
        if (start<p) {
            result=certify(score,ids,used,b,floor,u,v,largest,p,info);
            if (result>0) {
                /* Every uncomputed marginal score is below K exact scores.
                   Leaving those upper bounds in the array preserves top-K. */
                info[RESOLVED]=1;
                goto end;
            }
            result=conditional(x,rows,m,p,c,work,peers,h,ids+start,p-start,score);
            if (result) goto end;
            used+=p-start;
        }
    }
    result=choose_width(score,p,floor,b,0,&ignored);
    if (!info[LO]) info[LO]=info[HI]=result;
end:
    info[EVALUATED]=used;
    info[SKIPPED]=p-used;
    free(work);
    free(ids);
    return result;
}
