/* V15. Preserve V8's existing cross-fit path. On the remaining cases,
   screen before allocating a full projection, then compare keep,
   exchange and deletion with one common score and time surrogate. */
#include "../joint_peer/joint.c"

enum { SCREEN=6, PROFILE, NCONTEXT, MASK15, REGIME, TRIED, LATE, STAT_COUNT };

/* The V13 pooled direction is useful mainly when the leaders share
   signal. Stop as soon as even perfect alignment of unseen leaders
   cannot reach the required length. This certifies the gate only. */
static int coherent(const Matrix *x,const int64_t *rows,int m,int p,
                    const double *work,const double *origin,const double *rhs,int c,
                    const int64_t *context,int h) {
    if (h<2) return 0;
    double sum[384]={0.}, z[384];
    double required=sqrt(m*h*(1.+(h-1)/sqrt((double)h)));
    for (int t=0; t<h; ++t) {
        int j=(int)context[t];
        double align=0.;
        for (int a=0; a<c; ++a)
            align+=rhs[(size_t)a*p+j]*rhs[(size_t)a*p+context[0]];
        sample_column(x,rows,m,p,j,work,origin,z);
        for (int i=0; i<m; ++i) sum[i]+=align<0. ? -z[i] : z[i];
        double length=sqrt(inner(sum,sum,m));
        if (!isfinite(length)) return 0;
        if (length+(h-1-t)*sqrt((double)m)<required-1.e-8) return 0;
        if (t+1==h) return length>=required;
    }
    return 0;
}

EXPORT int triage(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *sums,
                    const int64_t *peers, double energy,
                    double *scores, int64_t *cols, int *stats, int64_t *context, int gate) {
    if (m!=384 || classes<0 || classes>m || p<=32) return -2;
    int c=classes ? classes : 1, status=-1;
    double *work=calloc((size_t)p*(4+c+H),sizeof(double));
    if (!work) return -1;
    if (scan(x,rows,m,p,target,classes,peers,work,cols)) goto done;
    double *scale=work+p, *rhs=scale+p, *origin=rhs+(c+H)*(size_t)p, *scratch=origin+p;
    const double diag=m+sqrt((double)m), b=m*energy/((m-1)*diag);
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
        int rc=refine(work,peers,p,m,c,k,energy,0,scores,scratch,cols+p,stats);
        if (rc) {status=rc; goto done;}
        /* If refine() abandoned a pathological partition, V8 still uses
           its initial support but the scratch votes are no longer valid. */
        if (!stats[ACTIVATED] && k>H) {
            for (int h=0; h<H; ++h) if (scores[peers[h]]==DBL_MAX) {
                status=k;
                goto done;
            }
            int nc=common(cols,NULL,k,scores,context);
            stats[PROFILE]=nc>0;
            stats[NCONTEXT]=nc;
            context[H]=nc;
            if (nc && scores[context[0]]>2.*log1p(p-k)*b) {
                double top=0., total=0.;
                for (int j=0; j<nc; ++j) top+=weight(scores[context[j]],b);
                for (int j=0; j<k; ++j) total+=weight(scores[cols[j]],b);
                if (gate && (top*sqrt((double)m)<total ||
                        !coherent(x,rows,m,p,work,origin,rhs,c,context,nc))) {
                    stats[SCREEN]=1;
                } else {
                    stats[SEARCHED]=1;
                    int q=expand(x,rows,m,p,work,origin,rhs,c,energy,scratch,scores,cols,k,
                                 context,nc,k/2<H ? k/2 : H,cols+p,cols+2*(size_t)p);
                    if (q<0) {status=q; goto done;}
                    stats[OFFERS]=q;
                }
            }
        }
    }
    status=k;
done:
    free(work);
    return status;
}

typedef struct { double a; int pos, bit; } Slot;
static int cheaper(const void *x, const void *y) {
    const Slot *a=x,*b=y;
    if (a->a==b->a) return b->pos-a->pos;
    return a->a<b->a ? -1 : 1;
}

typedef struct { double risk, gain; int dropped, mask, rid; } Plan;

typedef struct {
    int k, c, cap, fixed_ridge;
    double b, mass, budget, price, max_a;
    double h[3];
} Trade;

/* At fixed swap set and shrinkage, profiled loss is convex in the number
   discarded. Weakest first, protect the context and the incoming slots. */
static Plan profile(const Trade *t, const Slot *pool, int size, int mask) {
    Plan best={DBL_MAX,0.,0,mask,0};
    for (int r=0; r<3; ++r) {
        if (t->fixed_ridge && t->fixed_ridge!=r+1) continue;
        double h=t->h[r], removed=0., benefit=h*(2.-h), variance=h*h*t->b;
        int d=0;
        for (int j=0; j<size && d<t->cap; ++j) {
            if (pool[j].bit & mask) continue;
            double a=pool[j].a;
            if (removed+a>t->budget ||
                benefit*a >= variance+t->price*(2.*(t->k-d)+t->c)) break;
            removed+=a;
            ++d;
        }
        double k=t->k-d;
        double risk=(1.-h)*(1.-h)*t->mass+benefit*removed+
                    k*(variance+t->price*(k+1.+t->c));
        if (risk<best.risk) best=(Plan){risk,0.,d,mask,r+1};
    }
    return best;
}

/* B is the unmodified V14 validation objective. At fixed K the empty
   mask as well as all replacements have the very same profiled risk.
   Normalizing by validation energy makes the tradeoff scale-free. */
EXPORT int decide(int64_t *cols, int p, int k, int64_t n, int c, double energy,
                  const double *scores, const int64_t *context, int *stats,
                  const double *B, double norm, double gamma, int fixed, int ridge,
                  double *details) {
    const double m=384.;
    int q=stats[OFFERS], h=stats[NCONTEXT];
    if (q<0 || q>H || h<1 || h>H || n<448 || k<=H || k>=p ||
        !(energy>0.) || !(norm>0.) || ridge<0 || ridge>3) return -2;
    Trade t={.k=k, .c=c, .cap=fixed ? 0 : k/4, .fixed_ridge=ridge,
             .b=m*energy/((m-1.)*(m+sqrt(m))), .h={m/(m+sqrt(m)),.8,.5}};
    const int64_t *old=cols+p, *in=cols+2*(size_t)p;
    double min_a=DBL_MAX;
    for (int j=0; j<k; ++j) {
        double a=weight(scores[cols[j]],t.b);
        min_a=fmin(min_a,a);
        t.mass+=a;
    }
    if (!(t.mass>0.) || !isfinite(t.mass)) return -2;
    t.budget=t.mass/sqrt(m);
    t.price=gamma*t.mass/(m*p*(2.+H+c)/(double)n+(double)k*(k+1.+c));
    for (int r=0; r<3; ++r) {
        double u=t.h[r];
        t.max_a=fmax(t.max_a,(u*u*t.b+t.price*(2.*k+c))/(u*(2.-u)));
    }
    Slot *pool=NULL;
    int size=0;
    if (t.cap && min_a<=fmin(t.max_a,t.budget)) {
        pool=malloc((size_t)k*sizeof(Slot));
        if (!pool) return -1;
        for (int j=0; j<k; ++j) {
            double a=weight(scores[cols[j]],t.b);
            if (a>t.max_a || a>t.budget) continue;
            int bit=0, protected=0;
            for (int i=0; i<h; ++i) protected|=context[i]==cols[j];
            if (protected) continue;
            for (int i=0; i<q; ++i) if (old[i]==cols[j]) bit=1<<i;
            pool[size++]=(Slot){a,j,bit};
        }
        if (size>1) qsort(pool,size,sizeof(Slot),cheaper);
    }
    Plan best=profile(&t,pool,size,0);
    double low=best.risk;
    stats[TRIED]=1;
    for (int mask=1; mask<(1<<q); ++mask) {
        double gain=0.;
        for (int i=q-1; i>=0; --i) if (mask&(1<<i)) {
            double value=B[i*q+i];
            for (int j=i+1; j<q; ++j) if (mask&(1<<j)) value+=B[i*q+j];
            gain+=value;
        }
        /* Any deletion set compatible with this mask is feasible for the
           empty mask. Hence no mask can attain risk below low before gain. */
        double credit=t.mass*(gain/norm);
        if (low-credit>=best.risk-best.gain) continue;
        ++stats[TRIED];
        Plan other=profile(&t,pool,size,mask);
        if (other.risk-credit<best.risk-best.gain) {
            best=other;
            best.gain=credit;
        }
    }
    stats[MASK15]=best.mask;
    stats[REGIME]=best.rid;
    stats[LATE]=size;
    if (details) {
        details[0]=t.mass;
        details[1]=t.b;
        details[2]=t.price;
        details[3]=best.risk/t.mass;
        details[4]=best.gain/t.mass;
    }
    /* Match by original positions before replacing any column numbers. */
    int pos[H]={0};
    for (int i=0; i<q; ++i) if (best.mask&(1<<i)) {
        int left=0, right=k;
        while (left<right) {
            int mid=left+(right-left)/2;
            if (cols[mid]<old[i]) left=mid+1; else right=mid;
        }
        if (left==k || cols[left]!=old[i]) { free(pool); return -2; }
        pos[i]=left;
    }
    int d=0;
    for (int a=0; a<size && d<best.dropped; ++a) {
        if (pool[a].bit & best.mask) continue;
        cols[pool[a].pos]=-1;
        ++d;
    }
    free(pool);
    for (int i=0; i<q; ++i) if (best.mask&(1<<i)) cols[pos[i]]=in[i];
    int used=0;
    for (int i=0; i<k; ++i) if (cols[i]>=0) cols[used++]=cols[i];
    if (best.mask) qsort(cols,used,sizeof(int64_t),order_id);
    return used;
}
